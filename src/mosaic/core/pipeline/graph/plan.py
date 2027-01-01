"""What a recipe would do to a dataset: the identities, and what is already done.

**No step is left unresolved, and nothing waits on execution.** Step A's identity
is a function of its params; step B's is a function of its params plus A's
identity; step C's of B's. A topological walk is the whole mechanism, and it
closes because every term of an identifier is either in the recipe or on disk
before the graph runs: a feature-to-feature edge reads nothing at all, a tracks
variant is *minted* from the recipe's settings rather than read back from tables
an op has not written yet, and the entry set a ``scope_dependent`` step will hash
comes from :func:`~mosaic.core.pipeline.graph.scope.intended_scope`.

**A resolved ``run_id`` is never load-bearing at execution.** It drives the
preview, the cost estimate, validation and the decision to enqueue. It never
skips a step and never enters a downstream job's payload -- every step resolves
its own identity at its own start, and that is what makes prediction safe rather
than authoritative. A wrong resolution makes the preview wrong and the next call
corrects it; it cannot make a step read the wrong artifact. Do not optimize this
away by trusting a submitted identity.

**Granularity, said out loud because the opposite reading is natural and
expensive: failure records are per entry; jobs are per step with an entry list.**
One job per entry would multiply the multi-second feature-library import by the
entry count.

**Identity is a pure function of the recipe and the dataset, and the inventory is
read rather than handed over a wire.** A serialized inventory invites a stale or
fabricated snapshot, which is the one way this could produce a confidently wrong
answer. An injectable holder exists so a long-lived process can keep one between
calls, and so a test can build the world it is asserting about.

**A recipe that validates can still be refused by a dataset.** The plan records
each such problem at the place in the recipe that would change, and
:func:`plan_pipeline` raises them together in :class:`RecipeRefused`:

- A column that a step requires and the tracks tables lack, at ``inputs``. The
  plan reads the column names of the tables that each step reads, from the
  parquet footers, and checks the recipe's columns again with them
  (:func:`~mosaic.core.pipeline.graph.validate.check_planned_steps`). Validation reads
  only the columns that the schemas allow, and ``ANGLE`` is a caution there on
  any tracks.
  Read off ``mosaic_v1`` tables, which forbid it, it is a problem.
- An op step reading media that requires an analysis transcode and lacks its
  analysis derivative, at ``after``, unless a ``transcode`` step of target
  ``analysis`` is upstream of the step. The plan routes the step's entries as
  the op does, and the message names the transcode step to add.
- A ``convert-tracks`` or ``convert-labels`` step whose source format has no row
  in the raw index it reads, at ``params.source_format``.
"""

from __future__ import annotations

import json
import shlex
from collections import Counter
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, ClassVar, Final, Literal, cast

from mosaic.core.annotations.behavior_events import (
    BEHAVIOR_SERIES,
    BehaviorEventSet,
    read_behavior_events,
)
from mosaic.core.dataset import LinkUnreachableError, unnamed_file_selected
from mosaic.core.entry import CameraEntry, entry_token
from mosaic.core.filter_bounds import TimeWindow
from mosaic.core.json_object import JSON_OBJECT
from mosaic.core.label_converter import TracksPlacementRefused
from mosaic.core.media.facts_columns import AnalysisDerivativeMissingError
from mosaic.core.pipeline.entry_cameras import (
    indexed_cameras,
    route_cameras_read,
)
from mosaic.core.scope import Scope, empty_selector_refusal
from mosaic.core.wording import and_listed, counted

from ...nameless_entries import nameless_labels, split_nameless
from ..column_contract import PairRead
from ..applied_model import find_unusable_model
from ..definitions.fit_run import (
    refuse_unusable_fit_run,
    refuse_unusable_reference_run,
)
from ..definitions.scope import definition_scope
from ..definitions.store import (
    MODEL_FIELD,
    DefinitionModelMissing,
    DefinitionModelRefused,
    DefinitionReferenceMissing,
    is_definition_slug,
    parse_definition_slug,
)
from ..convert_ops import (
    ConvertLabelsOp,
    ConvertLabelsParams,
    ConvertTracksOp,
    ConvertTracksParams,
)
from .._views import entries_without_rows, variant_columns, written_frame_camera
from ..converted_table import SourceTableRefused
from ..manifest import (
    MixedTrackSchemas,
    tracks_table_columns,
    upstream_tracks_variants,
    view_camera_refusal,
)
from ..tracks_index import (
    AmbiguousTracksVariant,
    rows_without_tracklets,
)
from ..tracks_raw_index import read_tracks_raw_index
from ..inventory.cache import InventoryCache
from ..inventory.wire import RefitWire, asked_refit, refit_wire
from ..inventory.model import (
    ArtifactRef,
    ArtifactStatus,
    Coverage,
    Entry,
    FeatureRunRef,
    FramePredictionsRef,
    FrameRunRef,
    FrameSelectionRef,
    LabelsVariantRef,
    MediaDerivativeRef,
    MediaVariantRef,
    PredictionScoreRef,
    PreparedDatasetRef,
    TracksVariantRef,
    TrainedModelRef,
    reclassify,
)
from ..artifact_kinds import LINKED_KIND, ArtifactKind
from ..fit_scope import fitted_by
from ..index import (
    FitDrift,
    drifted_entries,
    feature_run_root,
    feature_run_roots,
    fit_drift,
)
from ..inventory.params import named_references, read_linked_run_params
from ..inventory.scan import (
    converted_entries,
    inventory as scan_inventory,
    narrow_target,
    reportable_universe,
    run_covered_entries,
)
from ..models import PREPARED_DATA_KINDS
from ..ops import (
    FROM_TRAINING,
    IdentityDeferred,
    ModelReference,
    OpIdentity,
    check_scope_takes,
    resolve_op_scope,
    ScopeRefused,
)
from ..plan_reads import PlanReads
from ..preprocess_layout import PREPROCESS_KIND
from ..label_series import TAG_TABLE_KEY, TAGS_SERIES, LabelRevisionRef
from ..resolve import resolve_references
from ..labels_index import AmbiguousLabelsVariant, labels_rows
from ..labels_source import (
    ResolvedLabelsSource,
    RevisionsSourceRefused,
    labels_kinds_read,
    labels_sources,
    recorded_cells_now,
    reads_revisions,
    scoring_revisions_read,
    several_variants_refusal,
)
from ..run import resolve_feature_identity
from ..storage_names import feature_slug_of
from ..tag_reads import (
    ResolvedTagTable,
    resolve_tag_table,
    tag_read_problems,
    tag_root_problem,
)
from ..types.feature import ReadsTags
from ..types.results import DefinitionModel, Result
from ..types.views import CameraViews
from ..track_space import TrackSpaceRefused
from .cameras import (
    CameraCandidates,
    CameraExpansion,
    Covered,
    TracksReading,
    UnsettledVariant,
    camera_expansion,
    cameras_as_text,
    camera_variants,
    entries_to_track_again,
    expand_cameras,
    expansion_targets,
    leaving_entries_out,
    media_steps,
    named_cameras,
    read_by_entry,
    recipe_scope_remark,
    recorded_expansion,
    recorded_variants,
    tracks_camera_problems,
    unknown_camera_in_scope,
    unlisted_camera_problems,
    unread_camera_problems,
    unread_view_problems,
    view_entry_sources,
    view_references,
)
from .digest import recipe_digest
from .heldout import deferred_scope_problem, held_out_fit_problem, listed
from .compatibility import TRACKS_DECLARATION, Reach, resolve_emits
from .conversion_remainder import (
    ConversionRemainder,
    UnnamedFiles,
    conversion_remainder,
    label_conversion_remainder,
)
from .joined_cameras import (
    JoinedCameras,
    ReferredTable,
    ViewedStep,
    ViewSource,
    viewed_sources,
)
from .lanes import lane_for
from .model import (
    BOUND_STATUS,
    COMPLETE_STATUSES,
    TRACKS_INPUT,
    BoundRef,
    FeatureStepSpec,
    OpStepSpec,
    Recipe,
    RecipeScope,
    Request,
    Step,
    StepRef,
    StepStatus,
    data_parents,
    params_step_refs,
    referenced_step_ids,
    refuse_pins_beside_apply,
)
from .resolve import (
    ResolvedStep,
    StepSpec,
    build_step_feature,
    build_step_op_params,
    declaration_catalog,
    declared_fit,
    tracks_read,
    views_params,
    definition_model_field,
    feature_class_for_slug,
    feature_parallelizable,
    op_class_for_kind,
    resolve_step_spec,
    run_reference_fields,
    tracks_reference_field,
)
from .columns import ColumnSet, measured_columns
from .individual_views import individual_view_problems
from .reach import UNDECLARED, feature_reach, reach_findings, recipe_reach
from .recipe_scopes import (
    RecipeScopes,
    ScopeNotes,
    camera_cautions,
    drop_served_scopes,
    replacement_cautions,
    resolve_recipe_scopes,
    unnarrowed_pins,
)
from .scope import intended_scope, media_universe, video_tracking_steps
from .source_reads import SourceNotes, source_costs
from .source_refusals import computed_entries, source_table_problems
from .step_ids import (
    bare_id_message,
    expanded_step_id,
    held_ids,
    id_is_named,
    names_in_both,
    scope_of_both,
    split_step_id,
    step_scope_keys,
    step_scope_of,
    unknown_camera_hint,
)
from .topo import (
    ancestors_of,
    parents_of,
    topological_order,
    tracks_before_labels,
    unread_steps,
)
from .validate import (
    MEDIA_FIELD,
    RecipeInvalid,
    check_planned_steps,
    missing_column_cautions,
    one_run_problems,
    pair_rules,
    planned_columns,
    reject_unless_valid,
    unnarrowable_message,
    source_level,
    step_levels,
)
from .wire import Problem

from ..tracking_roots import reads_media

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Mapping, Sequence

    import pandas as pd

    from mosaic.core.dataset import Dataset
    from mosaic.core.json_value import JsonValue
    from mosaic.core.manifest import DatasetLink, SplitRole
    from mosaic.core.params import Params
    from mosaic.core.pipeline.types import Feature

    from .._utils import ResolvedScope
    from ..artifact_kinds import LinkedKind
    from ..ops import Op
    from ..inventory.model import AnyRecord, DatasetInventory
    from .cleanup import CleanupPlan
    from .compatibility import Declaration, DeclarationCatalog, EntityLevel

__all__ = [
    "ArtifactView",
    "ConversionAdds",
    "CoverageShort",
    "DepsIncomplete",
    "HeldOnParents",
    "IdentityUnresolved",
    "MAX_SCOPE_SUGGESTION_CHARS",
    "MISSING_SAMPLE",
    "Plan",
    "PlannedStep",
    "Reason",
    "RecipeRefused",
    "Stalled",
    "WaitingOnResource",
    "asked_of",
    "conversion_view",
    "coverage_against",
    "covered_entries",
    "expansion_awaited",
    "in_expansion",
    "is_stalled",
    "narrow_to_step_scope",
    "plan_pipeline",
    "plans_without_scope",
    "request_expansion",
    "step_target",
    "takes_no_entries",
    "unscoped_expansion_target",
    "ViewGap",
]

MISSING_SAMPLE: Final = 5
"""How many missing entries a shortfall names.

A shortfall is acted on by a person deciding whether to proceed, and a list of
several hundred entry names is not read. Naming a few and counting the rest is
what makes the count mean something.
"""

MAX_SCOPE_SUGGESTION_CHARS: Final = 1_500
"""The most characters a coverage refusal spends on the scopes to paste.

The ``step_entries`` value and the ``--step-scope`` tokens count together. A
refusal that would exceed it says to narrow each reader to its parent's scope
and writes neither.
"""

# --- why a step is not simply running ------------------------------------------


@dataclass(frozen=True, slots=True)
class DepsIncomplete:
    """Something this step reads does not hold everything this step wants."""

    blocking: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class CoverageShort:
    """This step holds some of its scope and not the rest."""

    covered: int
    target: int
    missing: tuple[Entry, ...] = ()
    """A sample of what is absent, at most :data:`MISSING_SAMPLE` entries."""


@dataclass(frozen=True, slots=True)
class HeldOnParents:
    """Its parents are running, or waiting to. Set by whatever schedules work."""

    parents: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class WaitingOnResource:
    """Its lane's resource class is at capacity. Set by whatever schedules work."""

    resource_class: str
    in_use: int
    capacity: int


@dataclass(frozen=True, slots=True)
class Stalled:
    """Its last attempt succeeded and produced nothing new. See :func:`is_stalled`."""

    covered: int
    target: int
    missing: tuple[Entry, ...] = ()


@dataclass(frozen=True, slots=True)
class IdentityUnresolved:
    """This step, or something above it, cannot say what it will be called yet.

    What an op's ``IdentityDeferred`` becomes once it is reported rather than
    raised -- a training op whose data directory is written by an earlier step in
    the same graph has nothing to fingerprint until that step runs. It blocks the
    *preview*, never execution: the step resolves its own identity at its own
    start, where the directory does exist.

    Named apart from that exception on purpose. Two things called
    ``IdentityDeferred`` in one package, one raised and one reported, would have
    to be disambiguated at every call site handling both -- and this module is
    exactly such a site.

    Attributes:
        step: The step whose identity is unresolvable, which for a cascade is the
            one above rather than the one reporting.
        because: What is missing, in the words of whatever could not resolve it.
    """

    step: str
    because: str


type Reason = (
    DepsIncomplete
    | CoverageShort
    | HeldOnParents
    | WaitingOnResource
    | Stalled
    | IdentityUnresolved
)
"""Why a step is not simply running, as a flat tagged union with fields.

Flat rather than nested: a nested tree would be a three-repository wire contract
needing a golden fixture to keep from rotting, for a nesting case that does not
exist. Every state a view renders carries one of these, because "waiting" with no
explanation is what makes people mark work done by hand.
"""


def is_stalled(
    *, exited_clean: bool, terminal: bool, covered_before: int, covered_after: int
) -> bool:
    """Did the last attempt succeed without producing anything new?

    **A distinct state, and not a failure.** A feature legitimately producing
    fewer outputs than inputs never reads as complete and would otherwise be
    resubmitted forever; bounding that with an attempt counter renders a
    *correct* pipeline red and invites a retry that cannot succeed. So the
    condition is stated by what happened rather than by how many times: a
    terminal attempt, a clean exit, and coverage that did not move.

    Stop after **one** stall rather than after K, report ``covered/target`` with
    the missing sample, and require the same explicit gesture a coverage
    shortfall does. Defined here and enforced by whatever runs the plan, which is
    what keeps it from becoming a retry loop under a different name.
    """
    return terminal and exited_clean and covered_after <= covered_before


# --- the plan ------------------------------------------------------------------


def _drift_work(
    kind: Literal["feature", "op"],
    status: StepStatus,
    drift: tuple[Entry, ...],
    target: frozenset[Entry],
    *,
    currency_checked: bool = False,
) -> tuple[Entry, ...]:
    """The drifted entries a step recomputes: a feature step's, inside its target.

    Args:
        kind: The step's kind. An op step reading drift is still served, unless
            its op compares what it wrote with its sources.
        status: The step's status. Only ``complete-but-drifted`` has drift work,
            so a bound step and a pinned step, whose views read ``bound`` and
            ``complete``, have none.
        drift: The entries of the step's run whose sources moved.
        target: The entries the step is planned over.
        currency_checked: Whether the step is an op that names its stale tables
            (:attr:`~mosaic.core.pipeline.ops.Op.compares_written_tables`).

    Returns:
        The entries, sorted.
    """
    if status != "complete-but-drifted" or (kind != "feature" and not currency_checked):
        return ()
    return tuple(sorted(set(drift) & target))


@dataclass(frozen=True, slots=True)
class PlannedStep:
    """One step of a recipe, resolved against one dataset.

    Attributes:
        step_id: The step's id in the recipe, or ``<step>@<camera>`` for one camera
            of a step that the plan expands per camera (:mod:`~.cameras`).
        kind: Whether it runs a feature or an op.
        runs: The feature slug or op kind it runs.
        spec: Exactly what it takes to run it, entries already narrowed.
        lane: Which queue this work is offered to.
        parents: The steps it references, ``after`` included.
        status_parents: The parents it does not read entry by entry
            (:func:`_entry_parents`): those named only through a params
            reference, such as templates or a label map, which answer for what
            they were fitted on, and those named only by ``after``. A step scope
            sets no entry rule on them. The steps of a views reference, and the
            step below views that an op reads its tracks variant from, are read
            entry by entry and are not among them.
        stacked_parents: The parents a step that stacks its inputs reads through
            ``inputs``, set only when there are several. Together they answer
            for the step's entries, each entry from one of them, so the entry
            rules ask the union of their coverage and not each one's.
        run_id: What the run will be called, or ``None`` when neither it nor
            something above it can say yet.
        storage_name: Where a feature step's outputs live.
        tracks_variant: What an op step's tables will be named by, empty
            otherwise. **A different identifier from** ``run_id``.
        model_run_id: What names a training step's model, empty otherwise.
        labels_variant: What names a label conversion step's labels variant,
            empty otherwise.
        labels_kind: The label kind that variant is of, empty otherwise.
        artifact: What to look this step's outputs up by, or ``None`` for a kind
            whose coverage nothing reports.
        coverage: Which of the planned entries already exist. ``covers_all`` is
            what a single-artifact kind -- a trained model, a media derivative --
            says instead, because those are not addressed by entry.
        drift: Entries whose recorded sources have moved underneath the run.
        currency_checked: Whether the step's op names the tables it wrote that
            its sources have moved under. Its drift is then work, and a recipe
            runs the step to write those tables again.
        refit: What changed under the step's fit since it was fitted, ``None``
            while the inputs of its fit are unchanged and no request asks for a
            refit. A step reading ``complete-but-drifted`` for it fits again over
            its whole target. A pinned or bound step names it and keeps serving
            its run. A step the request asks to fit again (``Request.refit``)
            names it ``asked``, is not complete and is asked for its whole
            target, until its run records a fit by the request's attempt.
        status: Derived from coverage and consistency, never stored anywhere,
            or :data:`~.model.BOUND_STATUS` for a step the request binds to a run.
        finished: Whether the artifact records having finished. Beside the status
            rather than folded into it, because "never ran" and "ran and produced
            nothing" both read as ``absent`` and only one of them is a fault a
            consumer must refuse to chain onto.
        reason: Why this step is not simply running, or ``None``.
        parallelizable: Whether the step can compute several entries at once, as
            its feature or its op declares.
        scope_dependent: Whether the step's identity covers its set of entries,
            read off the built feature. ``False`` for an op.
        fits: Whether the step learns from the entries it covers, read off the
            built feature beside ``scope_dependent`` and ``False`` for an op. The
            held-out guard and :func:`~.heldout.refit_set` read the two together.
        temporal_reach: The frames on each side that one output row of the step
            depends on, read off the built feature under the step's own params
            (:mod:`~.reach`), or ``undeclared``. The feature's class-level answer
            stands in for a step whose identity is unresolved. ``undeclared`` for
            an op, whose reach the gap check passes through unchanged.
        pairs: The rows of a pair table that the step reads, ``once`` or
            ``each_perspective`` (:func:`~.validate.pair_rules`). ``None`` for
            a step without a pair rule, or whose ``agg`` is neither ``sum`` nor
            ``count``.
        unread: Whether no step that runs reads this one, because every step below
            it is a step the request binds to a run or is itself unread
            (:func:`~.topo.unread_steps`). The step is not computed and is recorded
            as settled, whatever its coverage.
        selected_entries: For a ``convert-tracks`` step that a scope narrows, the
            entries that scope selects among the raw rows of the step's format
            that name a sequence, sorted. ``spec.entries`` holds what the op is
            handed, which is the selector itself when a row of the format names
            no sequence. Empty for every other step, and for a conversion that no
            scope narrows.
        has_intended_entries: Whether the step takes its entries from the plan
            and has an intended set of them: the request or a step scope names
            one, or the plan's universe holds entries. A step that takes no
            scope has none. Such a step is never run under an unset scope, which
            would cover every entry.
        emptied: Whether the step has intended entries and every one of them is
            left out (:func:`_nothing_left`). It is settled without computing. For
            an id of an expanded step (:attr:`Plan.expansions`), a step scope
            leaves entries out as a quarantine does, and an op that takes no entry
            is emptied with a step that it reads. ``False`` while
            :attr:`Plan.deferred_by` is set, for such an id.
        excluded_entries: The entries that the step would cover were they not
            quarantined, sorted: its intended set within its step scope, without the
            entries it is planned over. The plan decides nothing by it. Empty for a
            bound, a pinned and an unread step, and for an op that takes no entries.
        held_exclusions: The *excluded_entries* whose output the step's run holds and
            would not compute again (:func:`_held_exclusions`), sorted. No other
            field counts them, and the plan decides nothing by them.
        data_parents: The steps whose output this one reads, through ``inputs``,
            ``tracks`` or a params reference. ``after`` is not among them. Empty
            for a bound step, which reads none.
        unreachable: For a feature step that reads tracks which are not stored,
            the entries it reads whose raw file cannot be reached
            (:mod:`~.source_reads`). 0 for every other step.
        tracks_reads: The conversions that one entry costs in such a step, at
            least, 0 for every other step.
        converted_bytes: About what the tables of the largest entry that such a
            step converts take in memory together. 0 for every other step, and
            while no table it reads is measured.
        neighbor_reads: Whether *tracks_reads* counts reads of an entry as the
            neighbor of another, which an end of a recording has fewer of. Not
            part of the wire.
    """

    step_id: str
    kind: Literal["feature", "op"]
    runs: str
    spec: StepSpec
    lane: str = ""
    parents: tuple[str, ...] = ()
    status_parents: tuple[str, ...] = ()
    stacked_parents: tuple[str, ...] = ()
    run_id: str | None = None
    storage_name: str = ""
    tracks_variant: str = ""
    model_run_id: str = ""
    labels_variant: str = ""
    labels_kind: str = ""
    artifact: ArtifactRef | None = None
    coverage: Coverage[Entry] = field(
        default_factory=lambda: Coverage[Entry](frozenset(), frozenset())
    )
    drift: tuple[Entry, ...] = ()
    currency_checked: bool = False
    refit: RefitWire | None = None
    status: StepStatus = "absent"
    finished: bool = False
    reason: Reason | None = None
    parallelizable: bool = False
    scope_dependent: bool = False
    fits: bool = False
    temporal_reach: Reach = UNDECLARED
    pairs: PairRead | None = None
    unread: bool = False
    selected_entries: tuple[Entry, ...] = ()
    has_intended_entries: bool = False
    emptied: bool = False
    excluded_entries: tuple[Entry, ...] = ()
    held_exclusions: tuple[Entry, ...] = ()
    data_parents: tuple[str, ...] = ()
    unreachable: int = 0
    tracks_reads: int = 0
    converted_bytes: int = 0
    neighbor_reads: bool = False

    @property
    def drift_work(self) -> tuple[Entry, ...]:
        """The drifted entries this step recomputes, sorted.

        A feature step reading ``complete-but-drifted`` recomputes its drifted
        entries inside its target. Drift outside the target is no work, and an
        op step that does not name its stale tables, a bound step and a pinned
        step have none. A step that is not complete has none either: it is asked
        for its drifted entries with its missing ones (:func:`_entries_for`).
        """
        return _drift_work(
            self.kind,
            self.status,
            self.drift,
            self.coverage.target,
            currency_checked=self.currency_checked,
        )

    @property
    def refit_asked(self) -> bool:
        """Whether the request asks this step to fit again and it has not yet."""
        return self.refit is not None and self.refit.asked

    @property
    def is_complete(self) -> bool:
        """Is there nothing left for this step to compute?"""
        return (
            self.status in COMPLETE_STATUSES
            and not self.drift_work
            and not self.refit_asked
        )

    @property
    def has_complete_run(self) -> bool:
        """Does the dataset hold a complete run of this step, drifted or not?

        A drifted run is still compared and scored, since superseded is not
        invalid. :attr:`is_complete` answers whether the step runs.
        """
        return self.status in COMPLETE_STATUSES


@dataclass(frozen=True, slots=True)
class ConversionAdds:
    """What one ``convert-tracks`` step brings that the tracks universe lacks.

    Attributes:
        entries: The entries that the step's raw rows name and that no tracks
            table holds.
        unnamed_files: The raw files of the step's format that name no
            sequence and that no table of the step's variant records as its
            source. Each holds entries that only reading it can list.
    """

    entries: frozenset[Entry]
    unnamed_files: int


@dataclass(frozen=True, slots=True)
class GrowthNote:
    """A feature step that reads an earlier run over fewer entries than the plan covers.

    Attributes:
        step: The step's id.
        read_run_id: The earlier run, which covers fewer entries than the step's
            target. For a scope-free step it is the step's own run. For a
            scope-dependent step it is the newest other finished run of the
            step's storage.
        covered: How many entries *read_run_id* covers, which are among the
            step's target.
        target: How many entries the step's target holds.
        made_run_id: The run the plan makes over the whole target beside
            *read_run_id*, set for a scope-dependent step. ``None`` for a
            scope-free step, which the plan completes in its own run.
        asked_all: Whether *read_run_id* was asked for every entry, so that the
            entries the plan adds to it are ones the dataset gained since. ``False``
            for a scope-free run asked for a chosen set of entries. ``True`` for a
            scope-dependent step, whose run records no such question, and for a run
            whose record cannot be read. Outside equality, as :attr:`Plan.growth`
            is.
    """

    step: str
    read_run_id: str
    covered: int
    target: int
    made_run_id: str | None = None
    asked_all: bool = field(default=True, compare=False)


@dataclass(frozen=True, slots=True)
class ViewGap:
    """An entry that a step over several cameras reads and that lacks some of them.

    Attributes:
        step: The step that reads the cameras.
        entry: The entry, which the run fails ``view_missing``.
        finding: What the entry lacks, as the plan's caution says it.
    """

    step: str
    entry: Entry
    finding: str


@dataclass(frozen=True, slots=True)
class Plan:
    """What a recipe would do to a dataset, resolved and not submitted.

    Attributes:
        recipe_digest: What names the recipe this plan is of.
        scope: The entries the graph is planned over. A step that the plan expands
            per camera can also cover an entry outside it, one to track again, so
            the entries that a plan covers are those of :func:`covered_entries`.
        steps: Every step, in topological order.
        problems: Why this dataset refuses the recipe, in topological order of
            their steps. Empty in a plan that :func:`plan_pipeline` returns
            with ``refuse`` set, because it raises :class:`RecipeRefused`
            instead.
        dataset_uuid: The ``uuid`` of the planned dataset's manifest, empty
            when the manifest records none.
        covers_dataset: Whether the plan was asked for no narrowing, so that it
            covers every entry the dataset can process. A plan naming each of
            those entries does not set it.
        video_tracking_steps: The recipe steps that run and write tracks from
            videos. A submission of such a plan records its entries
            (``Request.submitted_entries``). Not part of the wire or the
            fingerprint.
        step_scopes: The scopes narrowing single steps, keyed by step id, those
            resolved from the recipe's names among them. A step's target is
            ``scope`` narrowed by its own, and that of an id of an expanded step
            is the entries of its camera, narrowed likewise. Its coverage is
            measured against that (:func:`step_target`). A key is as the request
            wrote it, and one of a recipe step narrows each id of its
            expansion that is neither bound nor pinned (:meth:`step_scope`). A key
            whose ids are all bound or pinned, at least one of them pinned, is left
            out. A request's key of a recipe step replaces the step's recipe
            scope, and an empty one then leaves the step no key.
        splits: The role of each group the dataset's manifest names, which the
            held-out guard and the whole-dataset caution read. Empty for a
            dataset with no roles. Not part of the wire or the fingerprint.
        deferred_by: The conversion step whose entries the plan waits on, set
            when the dataset holds no tracks yet and the graph converts some. The
            plan's scope is empty then, and the held-out guard sees no group
            (:func:`~.heldout.deferred_fit_cautions` says so). ``None``
            otherwise. Not part of the wire or the fingerprint.
        scanned_files: The raw tracks files the scan indexed, counted for a plan
            whose scope holds no entry, which the whole-dataset caution names.
            0 otherwise. Not part of the wire or the fingerprint.
        bound: The ids of the steps a request binds to a run. They are not
            executed, so they fit nothing. Not part of the wire or the
            fingerprint.
        pinned: The ids of the steps a request pins to a run
            (``Request.pins``). They are not executed, and each reads complete
            over any scope when its run has finished. The fingerprint covers
            each with its run id when there are any.
        refit: The ids of the steps a request asks to fit again
            (``Request.refit``), as it names them, so one can name each camera of an
            expanded step. The fingerprint covers them when there are any.
        request_scope: The selector the plan was asked for, ``None`` for none.
            Kept for :func:`~.heldout.deferred_fit_cautions`, which cannot read
            groups out of a scope that selects no entries yet. Not part of the
            wire or the fingerprint.
        view_cautions: The definitions' run references that name a table on another
            camera's frames than the step's inputs
            (:meth:`~.joined_cameras.JoinedCameras.reference_cautions`), and the
            entries of a step that reads several cameras that lack one
            of them, which the run fails ``view_missing``. Those the media index lists
            no such camera for, and those whose camera it lists and that have no
            tracks of it, neither of which a submitted request has. The payload
            lists them with *column_cautions*, and the fingerprint leaves them out.
        view_gaps: Each entry of *view_cautions* and of the problems of the same
            kind that lacks a camera, for a caller that words its own remedy. Not
            part of the wire, the fingerprint or plan equality.
        column_cautions: The steps whose output will or may lack a column that
            follows from an input column (:func:`~.validate.missing_column_cautions`).
        reach_cautions: The classifiers planned for block cross-validation whose
            ``cv_gap_frames`` cannot be checked, because a step above them
            declares no reach or one no params bound (:func:`~.reach.reach_findings`).
            Their problems are in ``problems``. Not part of the wire or the
            fingerprint.
        unknown_camera: Each entry of the request that a read of the tracks
            naming no variant leaves without a row, with the variants of its
            rows. A caution names them. Empty under ``tracks_run_id``. Not part
            of the wire, the fingerprint or plan equality.
        source_notes: What the cautions and the command say once about the
            tracks that are not stored (:mod:`~.source_reads`). Not part of the
            wire, the fingerprint or plan equality.
        tracks_run_id: The tracks variant that each feature step without a
            ``tracks`` reference reads, ``None`` for each entry's one variant.
            The fingerprint covers it when it is set.
        locked: The steps an apply keeps as the request it names ran them
            (:func:`~.apply.derive_applied_fit`), in topological order. Each is a
            planned id: every id of its expansion names an expanded step. Empty
            for a plan that applies no fit. Not part of the fingerprint.
        track_space_refusals: The refusal of each feature step that would read
            tracks in a space it does not compute in, keyed by step id
            (:func:`~.step_preflight.track_space_refusals`). Each is also a
            problem at the step's ``inputs``. A step refuses with it at its
            start. Not part of the wire, the fingerprint or plan equality.
        conversion_adds: What each ``convert-tracks`` step adds to the tracks
            universe, keyed by step id, for a plan that covers the whole of a
            dataset that holds tracks. A step that adds nothing is not listed.
            The whole-dataset caution reads it. Not part of the wire, the
            fingerprint or plan equality.
        conversion_lost: The entries that each ``convert-tracks`` step's raw
            rows name and that no table of its variant answers for, keyed by
            step id, within the step's effective scope. A step with none is
            not listed, and a file that names no sequence adds none, because
            only reading it lists its entries. ``scope`` can lack them while no
            table holds them, so a ``scope_dependent`` step that
            reads the conversion's tracks is measured over them too
            (:func:`~.step_preflight.refuse_shortfall`). Not part of the wire,
            the fingerprint or plan equality.
        ambiguous_labels: The entry of two labeled variants that each feature
            step reading the labels of a kind with no variant named met, keyed
            by step id (:func:`~.step_preflight.labels_variant_refusal`). Each is
            also a problem at the step's ``labels``. A step refuses with it at
            its start. Not part of the wire, the fingerprint or plan equality.
        cleanup: The superseded runs of the plan's feature storages, and the
            runs of the recipes it retires, each removable or kept with its
            reason, when the plan was asked for them
            (:func:`~.cleanup.plan_with_cleanup`). ``None`` otherwise.
        tags_read: The revision of the tag table that the recipe scopes and the
            steps reading it were planned from, ``None`` when neither reads it or
            when the table was passed unwritten. Not part of the wire or the
            fingerprint.
        scorings_read: The revision of each scoring that the steps naming it
            without a ``revision`` were planned from, by the scoring's key. A key
            that was read from a payload not yet written has no revision and is
            absent. Not part of the wire or the fingerprint.
        expansions: The planned ids of each recipe step that the plan expands per
            camera, by the recipe's step id. The step's own id is first when it is
            planned too. A step that reads expanded steps with no camera in common
            has none. Empty for a plan that expands nothing. Not part of the wire,
            the fingerprint or plan equality.
        camera_targets: The entries that a request of this plan records per planned id
            (``Request.camera_targets``), before a step scope narrows them: those of
            each step that expands over cameras of its own, and of each step that
            reads one tracks variant that the plan chose for it. Not part of the
            wire, the fingerprint or plan equality.
        expansion_targets: The entries of each planned id of *expansions*, and of
            each step that takes its entries from the cameras that views read
            (:func:`~.cameras.view_entry_sources`), before a step scope narrows them
            and less the quarantined ones. Read through
            :func:`unscoped_expansion_target` and :func:`covered_entries`. Not part
            of the wire, the fingerprint or plan equality.
        expansion_awaited: The entries of *conversion_lost* that each planned id of
            *expansion_targets* covers once they are converted. Read through
            :func:`expansion_awaited`. Not part of the wire, the fingerprint or plan
            equality.
        joined: The cameras behind the rows of each step, read through
            :meth:`row_cameras`. ``None`` for a plan that :func:`plan_pipeline` did
            not make. Not part of the wire, the fingerprint or plan equality.
        untracked_cameras: Each camera of an entry of several without tracker or
            ``infer-*`` tracks (:attr:`~.DatasetInventory.untracked_cameras`), less
            those that a step of the plan tracks, for a plan that covers the whole
            dataset and reads the tracks. A caution counts their entries. Not part of
            the wire, the fingerprint or plan equality.
    """

    recipe_digest: str
    scope: frozenset[Entry]
    steps: tuple[PlannedStep, ...] = ()
    problems: tuple[Problem, ...] = ()
    dataset_uuid: str = ""
    covers_dataset: bool = False
    video_tracking_steps: tuple[str, ...] = ()
    step_scopes: Mapping[str, Scope] = field(
        default_factory=lambda: cast("dict[str, Scope]", {})
    )
    cleanup: CleanupPlan | None = None
    splits: Mapping[str, SplitRole] = field(
        default_factory=lambda: cast("dict[str, SplitRole]", {})
    )
    deferred_by: str | None = None
    scanned_files: int = field(default=0, compare=False)
    reach_cautions: tuple[Problem, ...] = ()
    column_cautions: tuple[Problem, ...] = ()
    view_cautions: tuple[Problem, ...] = ()
    view_gaps: tuple[ViewGap, ...] = field(default=(), compare=False)
    bound: frozenset[str] = frozenset()
    pinned: frozenset[str] = frozenset()
    refit: frozenset[str] = frozenset()
    request_scope: Scope | None = None
    tracks_run_id: str | None = None
    unknown_camera: Mapping[Entry, tuple[str, ...]] = field(
        default_factory=dict[Entry, tuple[str, ...]], compare=False
    )
    locked: tuple[str, ...] = ()
    track_space_refusals: Mapping[str, TrackSpaceRefused] = field(
        default_factory=dict[str, TrackSpaceRefused], compare=False
    )
    ambiguous_labels: Mapping[str, AmbiguousLabelsVariant] = field(
        default_factory=dict[str, AmbiguousLabelsVariant], compare=False
    )
    tags_read: LabelRevisionRef | None = None
    scorings_read: dict[str, int] = field(default_factory=dict[str, int])
    conversion_adds: Mapping[str, ConversionAdds] = field(
        default_factory=dict[str, ConversionAdds], compare=False
    )
    conversion_lost: Mapping[str, frozenset[Entry]] = field(
        default_factory=dict[str, frozenset[Entry]], compare=False
    )
    conversion_unnamed: Mapping[str, UnnamedFiles] = field(
        default_factory=dict[str, UnnamedFiles], compare=False
    )
    growth: tuple[GrowthNote, ...] = field(default=(), compare=False)
    expansions: Mapping[str, tuple[str, ...]] = field(
        default_factory=dict[str, tuple[str, ...]], compare=False
    )
    camera_targets: Mapping[str, frozenset[Entry]] = field(
        default_factory=dict[str, frozenset[Entry]], compare=False, repr=False
    )
    expansion_targets: Mapping[str, frozenset[Entry]] = field(
        default_factory=dict[str, frozenset[Entry]], compare=False, repr=False
    )
    expansion_awaited: Mapping[str, frozenset[Entry]] = field(
        default_factory=dict[str, frozenset[Entry]], compare=False, repr=False
    )
    joined: JoinedCameras | None = field(default=None, compare=False, repr=False)
    untracked_cameras: frozenset[CameraEntry] = field(
        default=frozenset(), compare=False
    )
    source_notes: SourceNotes = field(default_factory=SourceNotes, compare=False)
    # What the plan says about its step scopes. Internal, and in no wire.
    scope_notes: ScopeNotes = field(default_factory=ScopeNotes, compare=False)

    def row_cameras(self, step_id: str, entry: Entry) -> frozenset[str]:
        """The cameras that *step_id*'s rows of *entry* cover.

        Those of the tracks behind them, and for a step that reads several cameras,
        and the steps below it, those of every camera that its views name. Empty when
        none is known. Reads the dataset, on first use.
        """
        return frozenset() if self.joined is None else self.joined.of(step_id, entry)

    def step_scope(self, step_id: str) -> Scope | None:
        """The scope of :attr:`step_scopes` that narrows *step_id*, ``None`` for none."""
        held = held_ids(self.bound, self.pinned)
        return step_scope_of(self.step_scopes, step_id, held=held)

    def step(self, step_id: str) -> PlannedStep:
        """The planned step with this id, or ``KeyError``."""
        for planned in self.steps:
            if planned.step_id == step_id:
                return planned
        raise KeyError(f"no step {step_id!r} in this plan")

    @property
    def pending(self) -> tuple[PlannedStep, ...]:
        """Every step with work left, in topological order.

        An unread step has none, whatever its coverage, and neither has a step
        whose entries are all left out.
        """
        return tuple(
            planned
            for planned in self.steps
            if not (planned.is_complete or planned.unread or planned.emptied)
        )

    @property
    def is_complete(self) -> bool:
        """Has every step of this graph been computed over this scope?

        An unread step and one whose entries are all left out are not computed
        and do not count.
        """
        return not self.pending

    @property
    def run_ids(self) -> dict[str, str | None]:
        """What each step will be called, keyed by step id."""
        return {planned.step_id: planned.run_id for planned in self.steps}


def step_target(planned: PlannedStep, plan: Plan) -> frozenset[Entry]:
    """The entries *planned* is planned over: the plan's, narrowed by its scope.

    The plan's whole scope for a step without a step scope, which is every step
    of a request that names none. An id of an expanded step has the entries of
    its camera (:func:`~.cameras.expansion_targets`), narrowed likewise. They can
    include an entry outside the plan's scope, one to track again.
    """
    held = held_ids(plan.bound, plan.pinned)
    if in_expansion(plan, planned.step_id) or step_scope_keys(
        plan.step_scopes, planned.step_id, held=held
    ):
        return planned.coverage.target
    return plan.scope


def in_expansion(plan: Plan, step_id: str) -> bool:
    """Whether *step_id* has entries of its own in *plan*, in place of the plan's.

    True for a planned id of a step that *plan* expands per camera, the step's own id
    too when the plan keeps it for the entries of one camera, and for a step that takes
    its entries from the cameras that views read
    (:func:`~.cameras.view_entry_sources`).
    """
    return step_id in plan.expansion_targets


def unscoped_expansion_target(plan: Plan, step_id: str) -> frozenset[Entry]:
    """The entries of *step_id* before a step scope narrows them.

    Raises:
        KeyError: *step_id* has no entries of its own (:func:`in_expansion`).
    """
    return plan.expansion_targets[step_id]


def expansion_awaited(plan: Plan, step_id: str) -> frozenset[Entry]:
    """The unconverted entries that *step_id*, with entries of its own, covers later.

    Those of :attr:`Plan.conversion_lost` whose cameras in the media index give them
    to the id, before a step scope narrows it.
    """
    return plan.expansion_awaited.get(step_id, frozenset())


def covered_entries(plan: Plan) -> frozenset[Entry]:
    """The entries that any step of *plan* can cover before step scopes.

    The plan's scope, and the entries that its expanded steps track again.
    """
    return plan.scope.union(*plan.expansion_targets.values())


def plans_without_scope(kind: str) -> bool:
    """Whether a recipe plans op *kind* with no scope.

    An op declaring ``scope_takes = "none"`` reads no entry. One declaring
    ``entries_from_sources`` writes the entries of its own raw sources, which
    nothing enumerates before it runs. A scope given to such an op alone
    narrows what it reads, and only a step scope or the request's scope gives
    it one in a recipe.
    """
    op_cls = op_class_for_kind(kind)
    return op_cls is not None and (
        op_cls.scope_takes == "none" or op_cls.entries_from_sources
    )


def _reads_raw_sources(kind: str) -> bool:
    """Whether op *kind* declares ``entries_from_sources``."""
    op_cls = op_class_for_kind(kind)
    return op_cls is not None and op_cls.entries_from_sources


def _is_scoped_conversion(planned: PlannedStep) -> bool:
    """Whether *planned* is an op reading its raw sources that a scope narrows."""
    return (
        planned.kind == "op"
        and _reads_raw_sources(planned.spec.op_kind)
        and not planned.spec.entries.is_unset
    )


def takes_no_entries(planned: PlannedStep) -> bool:
    """Whether a recipe plans *planned* as an op with no scope.

    An op of ``scope_takes = "none"`` is always planned so. An op that declares
    ``entries_from_sources`` is planned so while neither the request's scope nor
    its step's scope is set, and covers the entries they select once one is. See
    :func:`plans_without_scope`.
    """
    return (
        planned.kind == "op"
        and plans_without_scope(planned.spec.op_kind)
        and not _is_scoped_conversion(planned)
    )


def asked_of(planned: PlannedStep, plan: Plan) -> tuple[Entry, ...]:
    """What this step should be asked to compute.

    The narrowed list where the plan produced one, and the whole scope otherwise:
    the step's target (:func:`step_target`), which a step scope narrows. A cold
    step and an all-or-nothing op step both get the whole of it.

    :attr:`Scope.is_unset` decides between the two. Every selector instance is
    truthy, and testing the selector itself keeps the whole-scope answer from
    ever being given.

    An op that :func:`takes_no_entries` is the one step that computes no
    entry, and it returns ``()``. Its unset selector means it covers none of
    them, inverting the rule above. A ``convert-tracks`` step that a scope
    narrows returns the entries that scope selects among its raw rows
    (:attr:`PlannedStep.selected_entries`), and reads no ``spec.entries``. The
    callers of this function query the failure store by entry, and reading the
    whole plan scope here would quarantine a training step over entries it never
    touched.

    A selector naming groups or sequences is refused. ``plan_pipeline``
    enumerates one against the tracks universe before any step is planned, and
    neither answer below fits it. The unset answer covers every entry in the
    plan and the named one covers none.

    Raises:
        ValueError: ``planned.spec.entries`` names groups or sequences instead
            of entries.
    """
    if takes_no_entries(planned):
        return ()
    if _is_scoped_conversion(planned):
        return planned.selected_entries
    entries = planned.spec.entries
    if entries.groups is not None or entries.sequences is not None:
        raise ValueError(
            f"asked_of returns the entries a step will compute and does not "
            f"read an index to enumerate them. Step {planned.step_id!r} was "
            f"given {entries!r}, which names groups or sequences. Plan the "
            f"recipe first and pass each step the Scope(entries=[...]) that "
            f"plan_pipeline enumerates."
        )
    if entries.is_unset:
        return tuple(sorted(step_target(planned, plan)))
    return tuple(sorted(entries.entry_pairs or ()))


class RecipeRefused(RecipeInvalid):
    """A valid recipe that one dataset cannot run, with every problem found.

    A subclass of :class:`~.validate.RecipeInvalid`, because a caller refusing a
    malformed recipe refuses this one in the same way.

    Attributes:
        plan: The plan that found the problems, ``problems`` included. A step
            whose identity a problem leaves unresolved has no ``run_id``.
    """

    lead: ClassVar[str] = "this recipe cannot be run on this dataset"

    def __init__(self, plan: Plan) -> None:
        self.plan: Plan = plan
        super().__init__(plan.problems)


@dataclass
class _Findings:
    """What the walk finds beside the identities: problems, and the tracks it read.

    Attributes:
        problems: The plan-time problems found while walking the steps.
        tracks: The columns of the tracks that each step reads, keyed by step
            id, for the steps whose tables were read.
        step_tracks: The same columns over each step's own entries, which a step
            scope narrows.
        view_tracks: The columns of the tables of each tracks variant that a step
            reads as a view, keyed by step id and camera. A table without rows
            has the columns of its variant, as a run gives it.
        variants: The columns of each variant that a table without rows was
            met of (:func:`~mosaic.core.pipeline._views.variant_columns`),
            ``None`` for a variant whose tables all lack rows.
        read: The column names of each table of a tracks variant over a set of
            entries, ``None`` naming the variant of each entry. Each pair is read
            once per plan.
        ambiguous_labels: The entry of two labeled variants that each step
            reading labels with no variant named met, keyed by step id.
    """

    problems: list[Problem] = field(default_factory=list)
    ambiguous_labels: dict[str, AmbiguousLabelsVariant] = field(default_factory=dict)
    tracks: dict[str, ColumnSet] = field(default_factory=dict)
    step_tracks: dict[str, ColumnSet] = field(default_factory=dict)
    view_tracks: dict[tuple[str, str], ColumnSet] = field(default_factory=dict)
    variants: dict[str, tuple[str, ...] | None] = field(default_factory=dict)
    read: dict[tuple[str | None, frozenset[Entry]], dict[Entry, tuple[str, ...]]] = (
        field(default_factory=dict)
    )

    def read_tracks(
        self,
        ds: Dataset,
        step_id: str,
        variant: str | None,
        target: frozenset[Entry],
        step_entries: frozenset[Entry],
    ) -> None:
        """Record the columns of the tracks that *step_id* reads, from their tables.

        A variant without tables yet, such as one that an op of this graph
        writes, records nothing, and the step's tracks stay as the schemas
        describe them. So do tables with no single answer, which a step that
        needs one reports through its identity, and a variant of two schema
        families, which :func:`~.step_preflight.refuse_mixed_reads` refuses.
        """
        tables = self._tables(ds, variant, target)
        columns = measured_columns(tables.values())
        if columns is not None:
            self.tracks[step_id] = columns
        own = measured_columns(
            names for entry, names in tables.items() if entry in step_entries
        )
        if own is not None:
            self.step_tracks[step_id] = own

    def read_view_tracks(
        self,
        ds: Dataset,
        step_id: str,
        camera: str,
        variant: str,
        target: frozenset[Entry],
        *,
        index: pd.DataFrame,
    ) -> None:
        """Record the columns of the *variant* that *step_id* reads for *camera*.

        A table without rows can lack columns, and a run fills it with those of
        its variant. Where the variant has no table with rows the run fails the
        entry, so its table says nothing about the columns.
        """
        tables = dict(self._tables(ds, variant, target))
        for entry in entries_without_rows(ds, index, variant, tables):
            if variant not in self.variants:
                filled = variant_columns(ds, variant)
                self.variants[variant] = (
                    None if filled is None else tuple(map(str, filled.columns))
                )
            names = self.variants[variant]
            if names is None:
                del tables[entry]
            else:
                tables[entry] = names
        columns = measured_columns(tables.values())
        if columns is not None:
            self.view_tracks[step_id, camera] = columns

    def _tables(
        self, ds: Dataset, variant: str | None, target: frozenset[Entry]
    ) -> dict[Entry, tuple[str, ...]]:
        """The column names of the tables of *variant* over *target*, read once."""
        key = (variant, target)
        if key not in self.read:
            try:
                tables = tracks_table_columns(
                    ds, variant, Scope(entries=sorted(target))
                )
            except (AmbiguousTracksVariant, MixedTrackSchemas):
                tables = {}
            self.read[key] = tables
        return self.read[key]


@dataclass(slots=True)
class _TagSource:
    """The one revision of the tag table that a plan reads.

    Resolved when the first recipe scope or step that reads the table asks, from
    the reference given, else the request's, else the payload its caller built,
    else the latest revision. Every later step reads the same table, and the
    revision it names is what each step's identity is then built from, so a
    revision written while the plan is made cannot split it.
    """

    ds: Dataset
    ref: LabelRevisionRef | None = None
    payload: bytes | None = None
    resolved: ResolvedTagTable | None = None
    failed: IdentityDeferred | KeyError | None = None

    def table(self, kind: str) -> ResolvedTagTable:
        """The table, resolved on the first call.

        A failure to choose a revision is kept and raised again by each later
        call.

        Raises:
            IdentityDeferred: No revision is indexed, or the one named is not.
            SeveralOrigins: Several datasets' revisions match and the reference
                names no origin.
            LabelSeriesTamperedError: The revision's bytes changed after it was
                indexed.
        """
        if self.failed is not None:
            raise self.failed
        if self.resolved is None:
            try:
                self.resolved = resolve_tag_table(
                    self.ds, self.ref, payload=self.payload, kind=kind
                )
            except (IdentityDeferred, KeyError) as exc:
                self.failed = exc
                raise
        return self.resolved

    def pin(self) -> tuple[LabelRevisionRef | None, bytes | None]:
        """The reference or payload that resolves to the table already read."""
        ref = None if self.resolved is None else self.resolved.ref
        if ref is None:
            return None, self.payload
        return ref, None

    @property
    def read(self) -> LabelRevisionRef | None:
        """The revision that was read, ``None`` when none was or it is unwritten."""
        return None if self.resolved is None else self.resolved.ref


@dataclass(slots=True)
class _ScoringSource:
    """The revisions of the scorings that a plan's reading steps are planned from.

    A key a caller names, or the request records, reads that revision. Every other
    key that a step names without a ``revision`` reads the latest indexed revision
    the first time a step resolves it, and every later step reads the same one, so
    a revision written while the plan is made cannot split it. A key that has a
    payload and no revision is read from the payload, which has no revision to
    record.

    Attributes:
        given: The revision to read for each key, from the call and the request.
        payloads: The events not yet written, by scoring key.
        read: The revision each step has read for a key it names without one.
        parsed: The events of each payload that :meth:`stand_in` parsed, ``None``
            for one that does not parse.
    """

    given: Mapping[str, int]
    payloads: Mapping[str, bytes]
    read: dict[str, int] = field(default_factory=dict[str, int])
    parsed: dict[str, BehaviorEventSet | None] = field(
        default_factory=dict[str, "BehaviorEventSet | None"]
    )

    @property
    def revisions(self) -> dict[str, int]:
        """The revision to read for each key a step names without one."""
        return {**self.read, **self.given}

    def record(self, found: Mapping[str, int]) -> None:
        """Keep the revisions that a step read, for the steps after it."""
        for key, revision in found.items():
            _ = self.read.setdefault(key, revision)

    def stand_in(self, key: str) -> int | BehaviorEventSet | None:
        """The revision given for *key*, else the events of its payload.

        It measures a run that recorded a key no resolved source of its step holds, so
        what other steps read as the latest revision is not among the answers. ``None``
        for a key with neither, and for a payload that does not parse, which the step
        that reads it is refused for.
        """
        revision = self.given.get(key)
        if revision is not None:
            return revision
        if key in self.payloads and key not in self.parsed:
            try:
                self.parsed[key] = read_behavior_events(self.payloads[key])
            except ValueError:
                self.parsed[key] = None
        return self.parsed.get(key)


@dataclass(slots=True)
class _InputLevels:
    """The entity level of each step's output, resolved when first asked."""

    recipe: Recipe
    catalog: DeclarationCatalog
    run_levels: Mapping[tuple[str, str], EntityLevel]
    resolved: tuple[dict[str, EntityLevel], frozenset[str]] | None = None

    def of_view(self, source: ViewSource) -> EntityLevel | None:
        """The level of what a view reads as *source*, ``None`` where unknown."""
        levels, unknown = self._steps()
        return source_level(source, levels, unknown, self.catalog, self.run_levels)

    def of(self, step_id: str) -> EntityLevel | None:
        """The level of step *step_id*'s output, ``None`` for a step not declared."""
        return self._steps()[0].get(step_id)

    def _steps(self) -> tuple[dict[str, EntityLevel], frozenset[str]]:
        """:func:`~.validate.step_levels` of the recipe, resolved once."""
        if self.resolved is None:
            self.resolved = step_levels(self.recipe, self.catalog, self.run_levels)
        return self.resolved


@dataclass(frozen=True, slots=True)
class _PlannedVariants:
    """The tracks variants that each planned step reads, known before it runs.

    A run reads the variants of its own tracks and views, and those of the runs
    upstream of it (:class:`~..inventory.params.TracksVariantWalk`). The steps above
    name them while their runs are unwritten. A variant that the plan cannot name is
    left out, so each one returned is read by the run.

    Attributes:
        stand_ins: The steps that a bound or pinned run stands in for, which is
            read for what it recorded.
        views: What each step over several cameras reads of each camera
            (:func:`_planned_views`).
        resolved: The walk's own mapping, which holds every step above the one asked.
        planned: As *resolved*.
    """

    ds: Dataset
    recipe: Recipe
    stand_ins: Collection[str]
    views: Mapping[str, Mapping[str, ViewSource]]
    resolved: Mapping[str, ResolvedStep]
    planned: Mapping[str, PlannedStep]
    reads: PlanReads
    known: dict[str, frozenset[str]] = field(default_factory=dict[str, frozenset[str]])

    def read_by(self, step: FeatureStepSpec, spec: StepSpec) -> frozenset[str]:
        """The variants of the tracks, the views and the inputs of a run of *step*."""
        found: set[str] = set()
        for item in step.inputs:
            if isinstance(item, StepRef):
                found |= self._of(item.step)
            elif spec.tracks_run_id is not None:
                found.add(spec.tracks_run_id)
            elif step.tracks is None:
                try:
                    found.update(self.reads.tracks_variants())
                except AmbiguousTracksVariant:
                    pass  # The step that reads the tracks reports it.
        for source in self.views.get(step.id, {}).values():
            found |= self.of_view(source)
        return frozenset(found - {""})

    def of_view(self, source: ViewSource) -> frozenset[str]:
        """The variants that a view reading *source* reads, itself or upstream."""
        if isinstance(source, str):
            return frozenset({source})
        if isinstance(source, tuple):
            return self._recorded(*source)
        if isinstance(self.recipe.step(source.step_id), OpStepSpec):
            above = self.resolved.get(source.step_id)
            made = "" if above is None else above.tracks_variant
            return frozenset({made} - {""})
        return self._of(source.step_id)

    def _of(self, step_id: str) -> frozenset[str]:
        """The variants that a run of step *step_id* reads, itself or upstream."""
        known = self.known.get(step_id)
        if known is None:
            known = self.known[step_id] = self._walk(step_id)
        return known

    def _walk(self, step_id: str) -> frozenset[str]:
        step = self.recipe.step(step_id)
        if not isinstance(step, FeatureStepSpec):
            return frozenset()
        if step_id in self.stand_ins:
            run = self.resolved.get(step_id)
            if run is None or run.run_id is None:
                return frozenset()
            return self._recorded(run.storage_name, run.run_id)
        found = set(self.read_by(step, self.planned[step_id].spec))
        # A run is also made from the runs that its params name, such as templates.
        for reference in params_step_refs(step.params).values():
            if reference.cameras is None:
                found |= self._of(reference.step)
        literal, _ = named_references(step.params)
        for run_key in literal:
            found |= self._recorded(*run_key)
        return frozenset(found)

    def _recorded(self, storage: str, run_id: str) -> frozenset[str]:
        return upstream_tracks_variants(self.ds, storage, run_id) or frozenset()


@dataclass(frozen=True, slots=True)
class _Resolution:
    """One step's identity, plus the one fact narrowing needs beyond it."""

    step: PlannedStep
    scope_dependent: bool = False
    """Whether this step's identity covers the set of entries in scope.

    Carried out of resolution rather than asked again later, because answering it
    means building the feature, and the resolution has one in hand.
    """
    fits: bool = False
    """Whether this step learns from the entries it covers, read beside the above."""
    reach: Reach | None = None
    """The temporal reach of the built feature, ``None`` where none was built."""
    problems: tuple[Problem, ...] = ()
    """What this dataset refuses in the step, found by resolving its identity."""
    ambiguous_labels: AmbiguousLabelsVariant | None = None
    """The entry of two labeled variants the step's labels met, when it met one."""
    labels_sources: Mapping[str, ResolvedLabelsSource] = field(
        default_factory=dict[str, ResolvedLabelsSource]
    )
    """The labels sources the identity was resolved from, by params field."""


def _op_reads_unpinned(planned: PlannedStep) -> bool:
    """Whether the op step *planned* reads the tracks naming no variant.

    Only a label conversion does, when its converter places the labels on the
    tracks and its params name no variant.
    """
    if planned.runs != ConvertLabelsOp.kind:
        return False
    if planned.spec.params.get(tracks_reference_field(planned.runs)) is not None:
        return False
    params = build_step_op_params(planned.spec)
    return isinstance(params, ConvertLabelsParams) and (
        ConvertLabelsOp().opens_tracks_files(params)
    )


def _unexecuted(
    bound: Iterable[str], pinned: Iterable[str], unread: frozenset[str]
) -> frozenset[str]:
    """The steps that a plan does not execute."""
    return unread.union(bound, pinned)


def plan_pipeline(
    ds: Dataset,
    recipe: Recipe,
    *,
    scope: Scope | None = None,
    request: Request | None = None,
    inventory: InventoryCache | None = None,
    quarantined: Iterable[Entry] = (),
    catalog: DeclarationCatalog | None = None,
    recorded: Mapping[str, str] | None = None,
    refuse: bool = True,
    step_scopes: Mapping[str, Scope] | None = None,
    bind: Mapping[str, BoundRef] | None = None,
    tracks_run_id: str | None = None,
    labels_run_ids: Mapping[str, str] | None = None,
    tag_revision: LabelRevisionRef | None = None,
    pins: Mapping[str, str] | None = None,
    refit: Iterable[str] | None = None,
    applies_request_id: str | None = None,
    ignore_unavailable: bool = False,
    revalidate: bool = True,
    series_payloads: Mapping[tuple[str, str], bytes] | None = None,
    currency_of: Collection[str] | None = None,
    scoring_revisions: Mapping[str, int] | None = None,
) -> Plan:
    """Resolve *recipe* against *ds*. Returns what to run; never submits it.

    It plans in the definition scope of *ds*, nested in the scope its caller
    entered, and loads no definition: a ``def:`` step is resolved from its
    sidecar, and its planned spec names the full digest of the version it
    resolved to.

    A step that reads media with no camera set is planned once per camera of the
    entries of several cameras, and with it every step that reads it
    (:mod:`~.cameras`). A *request* that has recorded its steps is planned over the
    steps it recorded, whatever the media index lists now.

    A recipe step's ``scope`` names split roles and sequence tags, which the plan
    resolves to a step scope (:func:`~.recipe_scopes.resolve_recipe_scopes`),
    unless the caller gives a scope for the step or every planned id of the step is
    bound or pinned. A name that does not resolve is a problem at
    ``step_scopes.<id>``, and the step and those below it have no
    ``run_id``. A *request* that has recorded its steps has its scopes recorded
    too, so no name is looked up for it.

    Several datasets can each index a revision of the tag table. A
    ``tag_revision``, given or the request's, that names none of them is a
    problem at ``tag_revision`` of each step that reads the table, saying to
    name one with ``origin_uuid``, and the step is left unresolved. Nothing is
    raised for it.

    Args:
        ds: The dataset. Read only -- planning writes nothing, not even a cache.
        recipe: The graph. Refused before *ds* is touched if it is malformed.
        scope: What to plan over. ``None`` falls back to the request's
            narrowing, and then to everything the dataset can process -- which,
            for a graph that produces its own tracks, is what there is media for.
        request: One submission's choices: its narrowing, and the out-of-graph
            pins in ``bind``, which resolve a step outright and are never
            overridden by anything derived here.
        inventory: A held inventory to read coverage from. One is built when
            none is given.
        quarantined: Entries to leave out. They narrow the *intended scope*, so a
            ``scope_dependent`` step's identity moves when entries are
            quarantined -- which is correct, and is the point: a model fitted on
            89 sequences is a different model from one fitted on 90.
        catalog: The declarations to resolve against. Built from the registries
            when not given.
        recorded: What a step's run was actually called, for the steps that have
            already run. **A resolved identifier is a prediction and a recorded
            one is a fact**, so where the two differ the fact governs -- for that
            step and for everything hashing it. It is how a caller executing a
            graph keeps the rest of it addressable after a step legitimately
            landed somewhere else, which is what a ``scope_dependent`` step does
            whenever fewer entries complete than were intended.
        refuse: Whether a problem this dataset finds with the recipe raises.
            Unset, the problems are recorded on the returned plan. A step that
            runs plans this way and refuses only the problems at its step.
            Set, the tracks tables are checked before any step resolves
            (:func:`~.step_preflight.refuse_mixed_schemas`), and the variant of
            each step naming one with a ``tracks`` reference once they have
            (:func:`~.step_preflight.refuse_mixed_reads`).
        step_scopes: Narrow single steps, keyed by step id. ``None`` falls
            back to the request's. Of a step planned once per camera, the recipe's
            id narrows every camera that is neither bound nor pinned and
            ``<step>@<camera>`` one, and both together narrow it to what both select.
            A step's target is the graph's narrowed by its scope, and a step reading
            another's entries through ``inputs``, ``tracks`` or views must be planned
            over a subset of that step's (over views, for the entries that have the
            camera), unless it is bound, pinned or unread.
        bind: The out-of-graph pins, keyed by step id, which resolve a step
            outright. ``None`` falls back to the request's. A bound step is
            the run it names and is never executed, and its descendants read
            that run. A bind of an op step, of a storage other than the step's
            own, or of a run that neither this dataset nor a linked one holds is a problem at
            ``bind.<id>``, and one naming no step a problem at ``bind``. A step
            planned once per camera is bound as ``<step>@<camera>``, and a bind of
            the recipe's id is a problem at ``bind.<id>``.
        tracks_run_id: The tracks variant that each feature step reading the
            tracks without a ``tracks`` reference reads. ``None`` falls back to
            the request's, and then to each entry's one variant. It also
            decides the entries the plan covers.
        labels_run_ids: The labels variant that each feature step reading a label
            kind reads, keyed by kind. ``None`` falls back to the request's, and
            then to each entry's one variant. A step whose params read the kind and
            whose labels reference names no conversion step is planned with the
            variant, as ``labels_run_id`` names it to ``run_feature``.
        tag_revision: The revision of the tag table that each step reading it is
            planned from. ``None`` falls back to the request's, then to the
            tags payload in *series_payloads*, then to the latest revision. It
            decides the identity of a step reading the table, and the plan
            records it in ``tags_read``.
        pins: The run each pinned step serves, keyed by step id. ``None``
            falls back to the request's. A pin overrides what *recorded* says
            of its step, the step reads complete over any scope when its run
            has finished, and the steps below it derive their identity from
            the run. A step planned once per camera is pinned as
            ``<step>@<camera>``.
        refit: The steps to fit again under their run ids, by step id, or by
            ``<step>@<camera>`` for one camera. ``None`` falls back to the
            request's. Each feature step it names that fits,
            and that neither *bind* nor *pins* names, is asked for its whole
            target and is not complete, until its run records a fit by the
            attempt the request assigns it. A name that is not a feature step
            of the recipe, a step that fits nothing (as one given a ``model``
            applies it) and a bound or pinned step are problems at ``refit``.
        applies_request_id: The finished request whose fit this plan applies.
            Its pins, its tracks variant and its locked steps are derived from
            that request (:func:`~.apply.derive_applied_fit`). ``None`` takes
            what the request records, and derives nothing.
        ignore_unavailable: Whether a step type that this installation cannot
            run is no problem. A step that runs sets it, so that a step beside
            one that needs a tool this worker lacks still runs.
        revalidate: Whether *inventory* is revalidated before it is read. A
            caller that revalidates its view on a schedule of its own unsets
            it, and the plan then reads the view as held.
        series_payloads: Revisions of a label series that the caller has built
            and not written, keyed by ``(series, key)``. The one seam for an
            unsaved revision. ``("tags", "dataset")`` is a tag table from
            ``tag_table_payload``: a step reading the table reads it when the
            request names no revision, in place of the latest one, so the plan is
            of a table that is not written yet. With neither, a step reading the
            table has no identity yet and reports it unresolved. ``("behavior",
            <key>)`` is the events of a scoring from ``behavior_events_payload``,
            read by a reference to the key that names no ``revision`` and that
            neither *scoring_revisions* nor the request gives one. The plan is
            then of a revision that is not written yet, and ``scorings_read``
            holds no revision of the key. A key with no revision and no payload
            leaves the steps reading it with no identity yet. The drift of a step
            that reads the payload is the drift it has once the payload is written.
        scoring_revisions: The revision to read for each scoring key that a labels
            source names without a ``revision``, by key. ``None`` falls back to
            the request's. A key that both name reads the argument's, and a key
            neither names reads a payload of *series_payloads*, then the latest
            indexed revision. It decides the identity of each step reading the
            scoring, and the plan records the revision each step read in
            ``scorings_read``. The drift of a step that reads a scoring compares its
            run with the revision or payload that the step reads. A bound step, and
            a pinned one whose labels do not resolve, has no source to read it from.
            Its run is compared with the revision given here or by the request, else
            with the payload, of each key it recorded, also where the step's own
            reference names another ``revision``. So is a pin to a run that read
            another scoring, for that scoring's key. That drift is shown and never
            computed. A recorded read of a linked dataset is then compared with the
            latest revision there, which no write of this dataset changes.
        currency_of: The op steps asked whether the tables they wrote are still
            current (:func:`_op_currency`), which reads every source table of a
            chained op. ``None`` asks every such step. A step that runs asks
            only itself: an op above it already ran in the request, and its
            drift is not this step's work.

    Returns:
        A :class:`Plan`: one :class:`PlannedStep` per step, in topological order.

    Raises:
        FeatureDefinitionsNotAllowed: The definition scope in force is disabled
            and a step names a feature definition. Raised before the recipe is
            validated.
        RecipeInvalid: The recipe is malformed. Raised before *ds* is read, and
            reporting every problem found rather than the first.
        RecordedExpansionUnreadable: The step ids or the camera targets that
            *request* recorded name no expansion of the recipe
            (``request_unreadable``).
        DefinitionDigestAmbiguous: A ``def:`` step names a digest prefix that more
            than one version of its definition starts with.
        RecipeRefused: The recipe validates and this dataset cannot run it, with
            every problem found. Raised only when *refuse* is set.
        StepRefused: The tracks tables in reach are of mixed schema families
            (``schema_family_mismatch``), or a step reads the tracks with no
            variant named while an entry holds two (``variant_ambiguous``).
            Raised before any step resolves, and only when *refuse* is set.
            Or a step whose ``tracks`` reference resolves to a variant of
            tables of two families (``schema_family_mismatch``), the first
            such step in topological order, raised after the walk and only
            when *refuse* is set.
            Or a feature step reads the labels of a kind with no variant named
            while an entry holds two (``variant_ambiguous``), the first such step
            in topological order, raised after the walk and only when *refuse* is
            set. Unset, it is a problem at the step's ``labels``.
            Or a feature step would read tracks in a space it does not compute
            in (``schema_family_mismatch``, the refusal ``run_feature`` raises),
            the first such step in topological order, raised after the walk and
            only when *refuse* is set. Unset, each is a problem at the step's
            ``inputs``.
            Or a pin is unusable (:func:`~.pins.refuse_unusable_pins`), raised
            after the walk whatever *refuse* says. Or the request that
            *applies_request_id* names cannot be applied, raised before the
            dataset's tracks are read.
        ValueError: *pins* and *applies_request_id* are both given,
            *series_payloads* holds a key that is neither ``("tags", "dataset")``
            nor of the ``"behavior"`` series, or a recipe scope names sequence
            tags and the tag table does not parse.
        LabelSeriesTamperedError: A step or a recipe scope reads a revision of
            the tag table, or a step of a scoring, whose bytes changed after it was
            indexed.
        ScopeRefused: *scope* holds an empty list, which selects nothing. Or an
            op step's scope is one that op's declaration does not accept, raised
            on the first such step rather than collected, because it takes the
            dataset to enumerate the selector against and so cannot be answered
            alongside the recipe problems above.
    """
    unknown_payloads = sorted(
        pair
        for pair in series_payloads or {}
        if pair != (TAGS_SERIES, TAG_TABLE_KEY) and pair[0] != BEHAVIOR_SERIES
    )
    if unknown_payloads:
        msg = (
            f"series_payloads holds {unknown_payloads[0]}, and only "
            f"{(TAGS_SERIES, TAG_TABLE_KEY)} and the keys of the "
            f"{BEHAVIOR_SERIES!r} series are read by a plan"
        )
        raise ValueError(msg)
    with definition_scope(ds, load=False):
        catalog = declaration_catalog() if catalog is None else catalog
        reject_unless_valid(recipe, catalog, ignore_unavailable=ignore_unavailable)
        if tag_revision is None and request is not None:
            tag_revision = request.tag_revision
        tags = _TagSource(
            ds,
            ref=tag_revision,
            payload=(series_payloads or {}).get((TAGS_SERIES, TAG_TABLE_KEY)),
        )
        scorings = _ScoringSource(
            given={
                **(request.scoring_revisions if request is not None else {}),
                **(scoring_revisions or {}),
            },
            payloads={
                key: payload
                for (series, key), payload in (series_payloads or {}).items()
                if series == BEHAVIOR_SERIES
            },
        )

        # A scope given here answers as a submission does. A recorded one that
        # holds an empty list still plans, and its step is refused when it runs.
        empty = "" if scope is None else empty_selector_refusal(scope)
        if empty:
            raise ScopeRefused(empty)
        narrowing = scope
        if narrowing is None and request is not None:
            narrowing = request.scope
        if tracks_run_id is None and request is not None:
            tracks_run_id = request.tracks_run_id
        if labels_run_ids is None:
            labels_run_ids = request.labels_run_ids if request is not None else {}
        if bind is None:
            bind = request.bind if request is not None else {}
        if applies_request_id is not None:
            # Imported here, because apply imports this module through request.
            from .apply import derive_applied_fit

            refuse_pins_beside_apply(pins, applies_request_id)
            fit = derive_applied_fit(
                ds,
                recipe,
                applies_request_id,
                tracks_run_id=tracks_run_id,
                catalog=catalog,
            )
            pins, tracks_run_id, locked = fit.pins, fit.tracks_run_id, fit.locked
        else:
            locked = tuple(request.locked) if request is not None else ()
        given_pins = pins is not None
        if pins is None:
            pins = request.pins if request is not None else {}
        if refit is None:
            refit = request.refit if request is not None else ()
        asked = frozenset(refit)
        executions = request.step_executions if request is not None else {}
        # Imported here, because step_preflight imports this module.
        from .step_preflight import (
            labels_variant_refusal,
            refuse_mixed_reads,
            refuse_mixed_schemas,
            track_space_refusals,
            unpinned_readers,
        )

        # An apply is recognized by the request that it names. Pins given beside a
        # request are a caller's own.
        applied_request = applies_request_id
        if applied_request is None and not given_pins and request is not None:
            applied_request = request.applies_request_id
        if step_scopes is None:
            step_scopes = request.step_scopes if request is not None else {}
        # A bound or pinned id takes no step scope. An apply's pins are among them.
        stand_ins = held_ids(bind, pins)
        # A submitted request records its scopes, so its plan looks up no name.
        named = RecipeScopes(step_scopes=dict(step_scopes))
        # Which steps serve runs is known only after the names are looked up, so
        # the lookup reads through a source of its own. The plan takes it over below
        # when a scope that remains reads the tag table.
        lookup = replace(tags)
        if not executions:
            named = resolve_recipe_scopes(
                ds,
                recipe,
                step_scopes,
                # An apply can pin the recipe's own id of a step that also has an
                # id per camera, and those take the recipe's scope.
                held=stand_ins if applied_request is None else frozenset(bind),
                tag_table=lookup.table,
            )
        narrowed = named.step_scopes
        entries = _step_entries(
            ds,
            recipe,
            catalog=catalog,
            request=request,
            narrowing=narrowing,
            tracks_run_id=tracks_run_id,
            bind=bind,
            served=() if applied_request is not None else pins,
            held=stand_ins,
            step_scopes=narrowed,
            quarantined=frozenset(quarantined),
        )
        intended, target = entries.intended, entries.target
        unscoped_writers, unknown_camera = (
            entries.unscoped_writers,
            entries.unknown_camera,
        )
        reads, candidates = entries.reads, entries.candidates
        scoped, expanded = entries.scoped, entries.expanded
        expansion = expanded.expansion
        # The planned steps. Of the document, only its digest and what a key of the
        # request names are read from here on.
        graph = expansion.recipe
        # A submission recorded the cameras of a submitted request, so only a
        # plan that is not of one reads the named request's.
        if applied_request is not None and not (
            request is not None and request.step_executions
        ):
            # Imported here, because apply imports this module through request.
            from .apply import refuse_other_cameras

            refuse_other_cameras(ds, recipe, expansion, applied_request, locked)
        expansions = {
            step_id: expansion.planned_ids(step_id) for step_id in expansion.cameras
        }
        addressed = {step.id: step for step in (*recipe.steps, *graph.steps)}
        fitted_before = pins
        if applied_request is not None:
            # The named request can have fit a camera that no entry here has.
            pins = {name: run for name, run in pins.items() if name in graph.ids}
        # A step whose every planned id is held serves its runs, so what the recipe
        # says of its scope is left out.
        served = frozenset(
            step.id
            for step in recipe.steps
            if (planned_ids := expansions.get(step.id, (step.id,)))
            and stand_ins.issuperset(planned_ids)
        )
        unused, named = drop_served_scopes(named, served)
        # Deleted from the mapping that the expansion's closure reads too.
        for key in unused:
            del narrowed[key]
        for damaged in named.damaged_tables.values():
            raise damaged
        if any(
            step.scope is not None
            and step.scope.sequence_tags is not None
            and (step.id in named.notes.phrases or step.id in named.unresolved)
            for step in recipe.steps
        ):
            tags = lookup
        dropped, pin_notes = unnarrowed_pins(
            narrowed,
            expansions=expansions,
            bound=bind,
            pinned=[name for name in pins if name in graph.ids],
            given=() if executions else step_scopes,
        )
        scope_notes = replace(
            named.notes,
            cautions=(*named.notes.cautions, *pin_notes.cautions),
            unresolved=frozenset(named.unresolved),
        )
        # The planned ids whose recipe scope did not resolve. A held one serves its
        # run, whatever its scope.
        unresolved = {
            planned_id: message
            for step_id, message in named.unresolved.items()
            for planned_id in expansion.planned_ids(step_id)
            if planned_id not in stand_ins
        }
        # A caller's scope for a step replaced its recipe scope. An empty one leaves
        # the step with no scope. A step held to runs takes no scope to replace.
        replaced = {
            step_id: phrase
            for step_id, phrase in named.replaced.items()
            if not stand_ins.issuperset(expansions.get(step_id, (step_id,)))
        }
        removed = frozenset(
            step_id for step_id in replaced if step_scopes[step_id].is_unset
        )
        # Deleted from the mapping that the expansion's closure reads too.
        for key in (*dropped, *removed):
            del narrowed[key]
        # A bound or pinned step, or one that no step reads, is not executed: it
        # reads no tracks and fits nothing.
        unread: frozenset[str] = unread_steps(graph, bind)
        exempt = _unexecuted(bind, pins, unread)
        # A step whose scope did not resolve is measured over the whole request,
        # which says nothing about it.
        unmeasured: frozenset[str] = exempt.union(unresolved)
        if refuse:
            refuse_mixed_schemas(
                ds,
                "",
                recipe=graph,
                tracks_run_id=tracks_run_id,
                scope=narrowing,
                bound=exempt,
                pinned_variants=expansion.pinned_variants,
                unsettled=expansion.unsettled,
            )
        pair_reads = pair_rules(graph, catalog)
        views = _planned_views(graph)
        view_levels = _recorded_view_levels(ds, catalog, views)
        levels = _InputLevels(graph, catalog, view_levels)
        deferred_by = _deferring_converter(ds, graph, narrowing, unscoped_writers)
        scoped_conversions = _scoped_conversions(ds, graph, narrowing, narrowed)

        held = InventoryCache(ds) if inventory is None else inventory
        if revalidate:
            _ = held.revalidate()
        viewed = target.union(*expanded.left.values())
        inv = held.get(scope=Scope(entries=sorted(viewed)) if viewed else None)
        # A pinned run was fit on entries of its own, which a view narrowed to this
        # plan's target would not measure it over. The held view cannot answer: it
        # keeps whatever scope it was first built with.
        pinned_inv = scan_inventory(ds, kinds=("feature",)) if pins else None

        resolved: dict[str, ResolvedStep] = {}
        planned: dict[str, PlannedStep] = {}
        variants = _PlannedVariants(
            ds, graph, stand_ins, views, resolved, planned, reads
        )
        steps: list[PlannedStep] = []
        findings = _Findings(problems=[*expansion.problems, *named.problems])
        if intended.cameras_named:
            findings.problems += unread_camera_problems(
                graph,
                intended.cameras_named,
                {
                    step.id: _step_target(
                        step.id, expanded.intended[step.id], narrowed, stand_ins
                    )
                    for step in graph.steps
                    if step.id not in unread
                },
                expanded.indexed,
                catalog=catalog,
                reported={
                    problem.step
                    for problem in expansion.problems
                    if problem.where == "params.camera"
                },
                recipe_scoped=scope_notes.phrases,
            )
            # A submission was refused for a camera left out, so a step of a
            # submitted request is not asked again.
            if request is None or not request.step_executions:
                findings.problems += unread_view_problems(
                    graph,
                    intended.cameras_named,
                    {
                        step.id: _step_target(
                            step.id, expanded.intended[step.id], narrowed, stand_ins
                        )
                        for step in graph.steps
                        if step.id not in exempt and step.id not in unresolved
                    },
                    expanded.indexed,
                    reported={
                        (problem.step, problem.where) for problem in expansion.problems
                    },
                    recipe_scoped=scope_notes.phrases,
                )
        scoped_out: dict[str, str] = {}
        # The unreachable runs that a definition's model or references name, merged
        # with the steps _link_unreachable_problems refuses after the walk.
        model_unreachable: list[Problem] = []
        remainders: dict[str, ConversionRemainder] = {}
        splits = ds.splits
        # The steps that have entries of their own, in place of the plan's.
        own_entries = expanded.ids | expanded.view_fed
        for step in topological_order(graph):
            step_entries = _step_target(
                step.id, expanded.left[step.id], narrowed, stand_ins
            )
            intended_entries = _step_target(
                step.id, expanded.intended[step.id], narrowed, stand_ins
            )
            takes_entries = not (
                isinstance(step, OpStepSpec) and plans_without_scope(step.kind)
            )
            per_camera = step.id in own_entries
            # A bound or pinned step serves its run, whatever its entries.
            if step.id in bind or step.id in pins:
                emptied = False
            elif not per_camera:
                emptied = takes_entries and _nothing_left(
                    intended_entries, step_entries
                )
            elif deferred_by is not None:
                # The conversion can still write entries of this camera.
                emptied = False
            elif takes_entries:
                # A request records no entry of an id that its submission emptied, so
                # the ids that follow it have none either.
                followed = [name for name in data_parents(step) if name in own_entries]
                emptied = (
                    _nothing_left(expanded.intended[step.id], step_entries)
                    or expansion.own_targets.get(step.id) == frozenset()
                    or (
                        not expanded.intended[step.id]
                        and bool(followed)
                        and all(planned[name].emptied for name in followed)
                    )
                )
            else:
                emptied = any(planned[name].emptied for name in data_parents(step))
            if emptied and per_camera:
                cause = _scope_that_emptied(step, intended_entries, scoped_out)
                if cause is not None:
                    scoped_out[step.id] = cause
            own_scope: Scope | None = step_scope_of(narrowed, step.id, held=stand_ins)
            # A camera of an expanded step with no entry is emptied instead, unless
            # no step reads it.
            scope_selects_none = (
                deferred_by is None
                and own_scope is not None
                and not intended_entries
                and (not per_camera or step.id in unread)
            )
            step_plan = _plan_step(
                ds,
                graph,
                step,
                catalog=catalog,
                inv=inv,
                target=step_entries,
                bind=bind,
                resolved=resolved,
                planned=planned,
                recorded={**(recorded or {}), **pins},
                problems=findings.problems,
                remainders=remainders,
                reads=reads,
                deferred_by=deferred_by,
                tracks_run_id=expansion.pinned_variants.get(step.id, tracks_run_id),
                unsettled=expansion.unsettled.get(step.id),
                refused_views=expansion.refused_views.get(step.id),
                unresolved_scope=unresolved.get(step.id),
                unread=step.id in unread,
                labels_run_ids=labels_run_ids,
                ambiguous_labels=findings.ambiguous_labels,
                pinned_inv=pinned_inv if step.id in pins else None,
                pinned_ids=pins,
                pair_read=pair_reads.get(step.id),
                tags=tags,
                scorings=scorings,
                levels=levels,
                variants=variants,
                asks_currency=currency_of is None or step.id in currency_of,
                scoped=scoped_conversions.get(step.id),
                emptied=emptied,
                scope_selects_none=scope_selects_none,
                cameras_named=intended.cameras_named,
                view_fed=expanded.view_fed,
            )
            step_plan = replace(
                step_plan,
                has_intended_entries=takes_entries
                and (
                    per_camera
                    or bool(intended_entries)
                    # An op step handed no entry reads an unset scope, which would
                    # cover every video, those added since the request among them.
                    or (request is not None and request.submitted_entries is not None)
                    or not intended.selector.is_unset
                    or own_scope is not None
                ),
                emptied=emptied,
                excluded_entries=(
                    tuple(sorted(intended_entries - step_entries))
                    if takes_entries and step.id not in exempt
                    else ()
                ),
            )
            if (
                isinstance(step, FeatureStepSpec)
                and id_is_named(asked, step.id)
                and step.id not in exempt
            ):
                step_plan = _with_asked_refit(
                    ds,
                    step,
                    step_plan,
                    catalog=catalog,
                    target=step_entries,
                    execution_id=executions.get(step.id, ""),
                )
            if isinstance(step, FeatureStepSpec):
                findings.problems.extend(_shared_run_problems(graph, step, resolved))
                for found in (
                    *_definition_model_run_problems(
                        ds, step, step_plan, bind=bind, pins=pins
                    ),
                    *_definition_reference_run_problems(
                        ds, step, step_plan, bind=bind, pins=pins
                    ),
                ):
                    if found.where == "link_unreachable":
                        model_unreachable.append(found)
                    else:
                        findings.problems.append(found)
                # A step bound or pinned to a run is not executed and fits nothing.
                # The guard does not wait on a step scope. A whole-dataset request
                # with none is the case it exists for.
                keys = step_scope_keys(narrowed, step.id, held=stand_ins)
                scope_key = next(iter(keys), None)
                # A step whose scope did not resolve has that problem alone.
                guarded = step.id not in unmeasured
                leak = (
                    None
                    if not guarded
                    else held_out_fit_problem(
                        step_plan,
                        step_entries,
                        splits,
                        narrowed=scope_key is not None,
                        scope_key=scope_key,
                        recipe_scoped=scope_notes.phrase_of(step.id) is not None,
                    )
                )
                if leak is None and deferred_by is not None and guarded:
                    # No entries to ask yet, but a scope that names the group says
                    # where the step will read.
                    leak = deferred_scope_problem(
                        step_plan,
                        splits,
                        request_scope=narrowing,
                        step_scope=own_scope,
                        scope_key=scope_key,
                        recipe_scoped=scope_notes.phrase_of(step.id) is not None,
                    )
                if leak is not None:
                    findings.problems.append(leak)
                if (
                    TRACKS_INPUT in step.inputs
                    and step.id not in unresolved
                    and step.id not in pins
                    and step.id not in expansion.unsettled
                    and (step.tracks is None or step_plan.spec.tracks_run_id)
                ):
                    # A tracks reference to a producer whose identity is unresolved
                    # does not name a variant, and its tables cannot be read.
                    findings.read_tracks(
                        ds,
                        step.id,
                        step_plan.spec.tracks_run_id,
                        expanded.left[step.id],
                        step_entries,
                    )
                for camera, source in views.get(step.id, {}).items():
                    # A step whose scope did not resolve has that problem alone.
                    if isinstance(source, str) and step.id not in unresolved:
                        findings.read_view_tracks(
                            ds,
                            step.id,
                            camera,
                            source,
                            expanded.left[step.id],
                            index=reads.tracks_index(),
                        )
                if (
                    step.id not in exempt
                    and step.id not in unresolved
                    and step.id not in expansion.unsettled
                    and catalog[step.feature].follows_ids
                ):
                    read = tracks_read(step, step_plan.spec)
                    lacking = [
                        row
                        for variant in read.variants
                        for row in rows_without_tracklets(
                            ds, variant, step_entries, index=reads.tracks_index()
                        )
                    ]
                    if lacking:
                        findings.problems.append(
                            _without_tracklets_problem(step, read.where, lacking)
                        )
            else:
                findings.problems.extend(
                    _conversion_source_problems(
                        ds, step, identified=step_plan.run_id is not None
                    )
                )
                findings.problems.extend(
                    _untranscoded_media_problems(
                        ds, graph, step, step_plan, catalog=catalog, planned=planned
                    )
                )
            if step.id in unread:
                step_plan = replace(step_plan, unread=True)
            planned[step.id] = step_plan
            steps.append(step_plan)
            resolved[step.id] = ResolvedStep(
                step_id=step.id,
                storage_name=step_plan.storage_name,
                run_id=step_plan.run_id,
                tracks_variant=step_plan.tracks_variant,
                model_run_id=step_plan.model_run_id,
                labels_variant=step_plan.labels_variant,
                labels_kind=step_plan.labels_kind,
            )

        from ..refusal import StepRefused

        if refuse and findings.ambiguous_labels:
            step_id, ambiguous = next(iter(findings.ambiguous_labels.items()))
            raise labels_variant_refusal(step_id, ambiguous) from ambiguous
        targets = {
            step_id: _step_target(step_id, expanded.left[step_id], narrowed, stand_ins)
            for step_id in planned
        }
        if refuse:
            refuse_mixed_reads(ds, graph, planned, targets=targets, exempt=unmeasured)
        refused_spaces = track_space_refusals(
            ds,
            graph,
            planned,
            catalog=catalog,
            targets=targets,
            exempt=unmeasured.union(expansion.unsettled),
        )
        findings.problems.extend(
            source_table_problems(
                ds,
                graph,
                planned,
                index=reads.tracks_index(),
                targets=targets,
                exempt=unmeasured.union(expansion.unsettled),
            )
        )
        costs, source_notes = source_costs(
            ds,
            graph,
            planned,
            reads=reads,
            targets=targets,
            exempt=unmeasured.union(expansion.unsettled),
            deferred=deferred_by is not None,
            narrowing=narrowing,
            step_scopes=narrowed,
            held=stand_ins,
        )
        for step_id, cost in costs.items():
            planned[step_id] = replace(
                planned[step_id],
                unreachable=cost.unreachable,
                tracks_reads=cost.tracks_reads,
                converted_bytes=cost.converted_bytes,
                neighbor_reads=cost.neighbors,
            )
        steps = [planned[found.step_id] for found in steps]
        for step_id, refusal in refused_spaces.items():
            if refuse:
                raise StepRefused(
                    "schema_family_mismatch", step_id, str(refusal), refusal.detail
                ) from refusal
            step = graph.step(step_id)
            where = (
                tracks_read(step, planned[step_id].spec).where
                if isinstance(step, FeatureStepSpec)
                else "inputs"
            )
            findings.problems.append(Problem(step_id, where, str(refusal)))
        other_camera = _tracks_camera_problems(
            planned,
            graph,
            expanded,
            candidates,
            targets=targets,
            exempt=unmeasured,
            whole=target,
            scoped=scoped,
            tracks_run_id=tracks_run_id,
            recipe_scoped=scope_notes.phrases,
        )
        findings.problems += other_camera
        joined = JoinedCameras(
            ds,
            graph,
            candidates,
            variants={
                step_id: found.spec.tracks_run_id
                if found.kind == "feature"
                else found.tracks_variant or None
                for step_id, found in planned.items()
                if step_id not in expansion.unsettled
            },
            named=named_cameras(graph, catalog),
            served={
                step_id: (found.storage_name, found.run_id)
                for step_id, found in planned.items()
                if step_id in {*bind, *pins} and found.run_id
            },
            targets=targets,
            views=views,
            frame_cameras=_planned_frame_cameras(planned, views),
        )
        findings.problems += joined.problems(
            skip=unmeasured.union(problem.step for problem in other_camera)
        )
        reference_cautions = joined.reference_cautions(
            _planned_run_references(graph, planned),
            skip=unmeasured.union(bind, pins),
        )
        reached = reach_findings(graph, steps, skip=exempt)
        problems = list(findings.problems)
        problems.extend(_pinned_input_problems(graph, pins))
        problems.extend(reached.problems)
        view_problems, view_cautions, view_gaps = _view_camera_findings(
            graph, planned, expanded, unmeasured, recipe_scoped=scope_notes.phrases
        )
        problems.extend(view_problems)
        problems.extend(
            _view_run_problems(
                ds,
                graph,
                planned,
                targets=targets,
                exempt=unmeasured.union(expansion.refused_views),
            )
        )
        problems.extend(
            individual_view_problems(
                ds,
                graph,
                planned,
                views,
                index=reads.tracks_index(),
                targets=targets,
                left=expanded.left,
                exempt=unmeasured.union(expansion.refused_views),
                level_of=levels.of_view,
                behind=variants.of_view,
                columns=partial(
                    planned_columns,
                    graph,
                    catalog,
                    tracks=findings.tracks,
                    view_tracks=findings.view_tracks,
                    view_levels=view_levels,
                ),
            )
        )
        problems.extend(
            _step_scope_problems(
                graph,
                addressed,
                planned,
                narrowed,
                catalog=catalog,
                bind=bind,
                pins=pins,
                deferred=deferred_by,
                scoped=scoped_conversions,
                expanded=expanded,
                expansions=expansions,
                recipe_scoped=scope_notes.phrases,
                removed=removed,
                unresolved=unresolved,
            )
        )
        problems.extend(
            _bind_problems(
                ds,
                addressed,
                expansions,
                planned,
                bind,
                cameras={
                    planned_id: camera
                    for planned_id, (_, camera) in expansion.origins().items()
                    if camera
                },
                joined=joined,
            )
        )
        problems.extend(
            _refit_problems(
                addressed,
                expansions,
                planned,
                asked,
                catalog=catalog,
                bind=bind,
                pins=pins,
            )
        )
        unreachable = _link_unreachable_problems(ds, steps)
        refused_for_links = {found.step for found in unreachable}
        problems.extend(unreachable)
        problems.extend(
            found for found in model_unreachable if found.step not in refused_for_links
        )
        # A step over views is checked here also without a table: only a plan
        # knows the cameras that name its columns.
        if findings.tracks or views:
            problems.extend(
                check_planned_steps(
                    graph,
                    catalog,
                    tracks=findings.tracks,
                    view_tracks=findings.view_tracks,
                    view_levels=view_levels,
                    ignore_unavailable=ignore_unavailable,
                    broken=expansion.refused_views,
                )
            )
        order = {
            planned_step.step_id: index for index, planned_step in enumerate(steps)
        }
        # A problem can name the recipe's step, which need not be planned.
        for step_id, planned_ids in expansions.items():
            if planned_ids:
                _ = order.setdefault(step_id, order[planned_ids[0]])
        # An entry that the plan covers concerns it only where a step reads the
        # tracks naming no variant.
        if unknown_camera and not (
            unpinned_readers(graph, None, exempt)
            or any(
                planned_step.kind == "op"
                and planned_step.step_id not in exempt
                and _op_reads_unpinned(planned_step)
                for planned_step in steps
            )
        ):
            unknown_camera = {
                entry: variants
                for entry, variants in unknown_camera.items()
                if entry not in intended.entries
            }
        lost = _conversion_lost(remainders)
        unnamed = {
            step_id: remainder.files
            for step_id, remainder in remainders.items()
            if remainder.files.groups
        }
        awaited = _expansion_awaited(expanded, lost)
        problems.extend(
            _unplanned_camera_problems(
                ds,
                expanded,
                lost,
                unnamed,
                scoped,
                awaited=awaited,
                narrowing=narrowing,
                step_scopes=narrowed,
                held=stand_ins,
                recipe_scoped=scope_notes.phrases,
            )
        )
        problems.extend(
            _part_camera_problems(
                ds,
                graph,
                expanded,
                scoped,
                cameras_named=intended.cameras_named,
                exempt=exempt,
                submitted=request is not None and bool(request.step_executions),
            )
        )
        # A request that names a variant reads that one.
        if tracks_run_id is None:
            problems.extend(
                _two_variant_problems(
                    graph,
                    catalog,
                    expanded,
                    {
                        step_id: remainder.target - remainder.unnamed
                        for step_id, remainder in remainders.items()
                    },
                    scoped,
                    targets=targets,
                    converted_before=lambda: converted_entries(ds),
                    with_video=lambda: media_universe(ds),
                    exempt=unmeasured,
                    recipe_scoped=scope_notes.phrases,
                )
            )
        # Built once the walk has told whether a step fits, and the plan which keys
        # it refuses.
        scope_notes = replace(
            scope_notes,
            cautions=(
                *scope_notes.cautions,
                *replacement_cautions(
                    replaced,
                    given={
                        step_id: _scope_summary(step_scopes[step_id], spaced=True)
                        for step_id in replaced
                    },
                    guarded_by_tag=_fits_under_a_tag(
                        recipe, replaced, planned, expansions
                    ),
                ),
                *camera_cautions(
                    step_scopes,
                    step_scopes=narrowed,
                    phrases=scope_notes.phrases,
                    intended=expanded.intended,
                    held=stand_ins,
                    refused={found.where for found in problems},
                ),
            ),
        )
        plan = Plan(
            recipe_digest=recipe_digest(recipe),
            scope=target,
            steps=_with_held_exclusions(ds, steps, inv),
            problems=tuple(
                sorted(problems, key=lambda found: order.get(found.step, -1))
            ),
            dataset_uuid=ds.uuid or "",
            covers_dataset=intended.selector.is_unset,
            video_tracking_steps=entries.video_tracking_steps,
            step_scopes=narrowed,
            splits=splits,
            deferred_by=deferred_by,
            scanned_files=0 if viewed else _scanned_tracks_files(ds),
            reach_cautions=reached.cautions,
            view_cautions=(*view_cautions, *reference_cautions),
            view_gaps=tuple(view_gaps),
            column_cautions=missing_column_cautions(
                graph,
                catalog,
                tracks=findings.step_tracks,
                skip=exempt,
                ignore_unavailable=ignore_unavailable,
            ),
            bound=frozenset(bind),
            pinned=frozenset(step_id for step_id in pins if step_id in planned),
            refit=asked,
            request_scope=narrowing,
            tracks_run_id=tracks_run_id,
            unknown_camera=unknown_camera,
            locked=_locked_steps(expansion, locked, steps),
            track_space_refusals=refused_spaces,
            ambiguous_labels=findings.ambiguous_labels,
            source_notes=source_notes,
            scope_notes=scope_notes,
            tags_read=tags.read,
            scorings_read=dict(scorings.read),
            conversion_adds=(
                _conversion_adds(remainders, frozenset(intended.entries))
                if intended.selector.is_unset and deferred_by is None and target
                else {}
            ),
            conversion_lost=lost,
            conversion_unnamed=unnamed,
            growth=(
                _growth_notes(
                    steps,
                    inv,
                    targets=targets,
                    # The expansions of one step share a storage, whose newest
                    # other run can be of another camera.
                    skip=exempt
                    | {
                        planned_step.step_id
                        for planned_step in steps
                        if planned_step.scope_dependent
                        and planned_step.step_id in expanded.ids
                    },
                )
                if intended.selector.is_unset and deferred_by is None
                else ()
            ),
            expansions=expansions,
            expansion_targets={
                step_id: expanded.left[step_id] for step_id in own_entries
            },
            camera_targets={
                step_id: expanded.left[step_id]
                for step_id in graph.ids
                if step_id in expansion.pinned_variants
                or expansion.origins().get(step_id, ("", ""))[0]
                in expansion.own_cameras
            },
            expansion_awaited=awaited,
            joined=joined,
            untracked_cameras=(
                _untracked_cameras(
                    graph,
                    inv.untracked_cameras,
                    named=joined.named,
                    targets=targets,
                    catalog=catalog,
                )
                if intended.selector.is_unset
                and any(
                    planned_step.kind == "feature" or _op_reads_unpinned(planned_step)
                    for planned_step in steps
                )
                else frozenset()
            ),
        )
        found_empty = _emptied_parent_problems(
            graph, plan, scoped_out, expansion.refused_views
        )
        if found_empty:
            plan = replace(
                plan,
                problems=tuple(
                    sorted(
                        [*plan.problems, *found_empty],
                        key=lambda found: order.get(found.step, -1),
                    )
                ),
            )
        if pinned_inv is not None:
            # Imported here, because pins imports this module.
            from .pins import refuse_unusable_pins

            refuse_unusable_pins(
                ds,
                recipe,
                plan,
                pins,
                inventory=pinned_inv,
                applied=applied_request is not None,
            )
        if applied_request is not None:
            from .pins import refuse_unfitted_apply

            refuse_unfitted_apply(plan, applied_request, fitted_before, served=exempt)
        if refuse and plan.problems:
            raise RecipeRefused(plan)
        return plan


@dataclass(frozen=True, slots=True)
class _ExpandedSteps:
    """The steps that a plan walks, with the entries of each before a step scope.

    Attributes:
        expansion: The planned steps.
        left: The entries of each planned id, less the quarantined ones.
        intended: The entries of each planned id, the quarantined ones included.
        ids: The planned ids of the steps that expand.
        view_fed: The planned ids that do not expand and take their entries from the
            cameras that views read (:func:`~.cameras.view_entry_sources`).
        entry_cameras: The cameras of each entry that the expansion was read over.
            Empty for one that a request recorded.
        cameras_named: The cameras that the scope names of each entry.
        indexed: The cameras of each entry in the media index, read where the scope
            names cameras.
    """

    expansion: CameraExpansion
    left: Mapping[str, frozenset[Entry]]
    intended: Mapping[str, frozenset[Entry]]
    ids: frozenset[str]
    view_fed: frozenset[str]
    entry_cameras: Mapping[Entry, tuple[str, ...]]
    cameras_named: Mapping[Entry, frozenset[str]]
    indexed: Mapping[Entry, tuple[str, ...]]


def _expanded_steps(
    ds: Dataset,
    recipe: Recipe,
    *,
    catalog: DeclarationCatalog,
    request: Request | None,
    narrowing: Scope | None,
    intended: frozenset[Entry],
    unknown_camera: Collection[Entry],
    quarantined: frozenset[Entry],
    cameras_named: Mapping[Entry, frozenset[str]],
    candidates: CameraCandidates,
    reading_tracks: Collection[str],
    scoped: Covered,
) -> _ExpandedSteps:
    """Expand *recipe* per camera, as *request* recorded it or as the data has it.

    The cameras are read over the *intended* entries, because a quarantine takes
    entries from a planned step and does not remove the step. A camera of
    *cameras_named* that an entry does not list is a problem of the expansion.
    *reading_tracks* are the feature steps of *recipe* that read the tracks of a
    variant that nothing names, of the *candidates* that the entries hold. *scoped*
    gives the entries that the step scopes leave a planned id.

    Raises:
        RecordedExpansionUnreadable: *request* recorded no expansion of *recipe*.
    """
    again = entries_to_track_again(unknown_camera)
    # An unpinned read is over the whole index, whatever the plan covers.
    chooses = bool(reading_tracks) and candidates.has_choice(candidates.entries())
    entry_cameras: Mapping[Entry, tuple[str, ...]] = {}
    if request is not None and request.step_executions:
        expansion = recorded_expansion(
            recipe,
            request.step_executions,
            catalog=catalog,
            camera_targets=request.camera_targets,
            request_id=request.request_id,
        )
        # The plan's entries come from the tracks once there are any. The first
        # tracks that one step writes hold its entries alone.
        asked = frozenset(
            entry for entries in expansion.own_targets.values() for entry in entries
        )
        if asked:
            again |= narrow_target(asked & media_universe(ds), narrowing)
        expansion = recorded_variants(
            expansion,
            reading_tracks,
            candidates,
            scoped=scoped,
            left=intended - quarantined,
        )
    elif chooses or media_steps(recipe, catalog):
        entry_cameras = indexed_cameras(ds)
        judged = intended
        if chooses and not candidates.has_choice(intended):
            judged |= candidates.entries()
        expansion = camera_expansion(
            recipe,
            entry_cameras,
            catalog=catalog,
            target=intended | again,
            cameras_named=cameras_named,
            reading_tracks=reading_tracks,
            variants=camera_variants(
                candidates,
                entry_cameras,
                target=intended,
                judged=judged,
                cameras_named=cameras_named,
            )
            if chooses
            else None,
            candidates=candidates,
            covered=lambda step_id, entries: scoped(step_id, entries - quarantined),
        )
    else:
        # Nothing expands, and a ``cameras`` reference is still checked.
        expansion = expand_cameras(recipe, {}, catalog=catalog, bare_kept=())
    indexed = entry_cameras
    if cameras_named:
        indexed = entry_cameras or indexed_cameras(ds)
        unlisted = unlisted_camera_problems(
            cameras_named, indexed, nameless=media_universe(ds) - indexed.keys()
        )
        expansion = replace(expansion, problems=(*unlisted, *expansion.problems))
    return _ExpandedSteps(
        expansion=expansion,
        left=expansion_targets(
            expansion,
            intended - quarantined,
            entry_cameras,
            track_again=again - quarantined,
            cameras_named=cameras_named,
        ),
        intended=expansion_targets(
            expansion,
            intended,
            entry_cameras,
            track_again=again,
            cameras_named=cameras_named,
        ),
        ids=frozenset(
            planned_id
            for step_id in expansion.cameras
            for planned_id in expansion.planned_ids(step_id)
        ),
        view_fed=frozenset(view_entry_sources(expansion)),
        entry_cameras=entry_cameras,
        cameras_named=cameras_named,
        indexed=indexed,
    )


@dataclass(frozen=True, slots=True)
class _StepEntries:
    """The steps that a plan walks and the entries it reads them over.

    Attributes:
        intended: What the scope resolves to.
        target: The entries of the scope, less the quarantined ones.
        unscoped_writers: The step types that write tracks and take no scope.
        unknown_camera: The entries that an unpinned read leaves out because their
            tracks are of unknown camera, with their variants.
        reads: The index reads that the plan shares.
        candidates: The tracks variants of each entry.
        scoped: The entries that the step scopes leave a step.
        expanded: The steps, with the entries of each.
        video_tracking_steps: The steps that run and write tracks from videos.
    """

    intended: ResolvedScope
    target: frozenset[Entry]
    unscoped_writers: frozenset[str]
    unknown_camera: Mapping[Entry, tuple[str, ...]]
    reads: PlanReads
    candidates: CameraCandidates
    scoped: Covered
    expanded: _ExpandedSteps
    video_tracking_steps: tuple[str, ...]


def _step_entries(
    ds: Dataset,
    recipe: Recipe,
    *,
    catalog: DeclarationCatalog,
    request: Request | None,
    narrowing: Scope | None,
    tracks_run_id: str | None,
    bind: Mapping[str, BoundRef],
    served: Collection[str],
    held: Collection[str],
    step_scopes: Mapping[str, Scope],
    quarantined: frozenset[Entry],
) -> _StepEntries:
    """Resolve the entries of a plan and expand *recipe* over them.

    Args:
        ds: The dataset.
        recipe: The document.
        catalog: The declarations of the step types.
        request: The request planned for, with the steps that it recorded.
        narrowing: The scope of the plan.
        tracks_run_id: The variant that the request names.
        bind: The bound steps.
        served: The steps of the document that a caller pinned, which read no tracks.
            The pins of an apply are not among them. They name planned ids, and a step
            has one per camera although its own id is pinned.
        held: The ids that take no step scope (:func:`~.step_ids.held_ids`), the
            pins of an apply included.
        step_scopes: The step scopes, keyed as written.
        quarantined: The entries to leave out.
    """
    # Imported here, because step_preflight imports this module.
    from .step_preflight import unpinned_readers

    # A converter of raw files writes whatever entries its files hold,
    # narrowed only by its step scope and the request's scope. Those
    # entries need not have media. The media universe is therefore not its
    # target, as it is a tracker's.
    writers = [
        name
        for name, declared in catalog.entries.items()
        if declared.produces.writes_tracks
    ]
    unscoped_writers = frozenset(name for name in writers if plans_without_scope(name))
    # A bound, pinned or unread step is not executed.
    idle = {*bind, *served, *unread_steps(recipe, bind)}
    video_trackers = [
        name for name in writers if catalog.entries[name].consumes.reads_media
    ]
    intended = intended_scope(
        ds,
        recipe,
        narrowing,
        tracks_run_id=tracks_run_id,
        produces_tracks=[name for name in writers if name not in unscoped_writers],
        video_trackers=video_trackers,
        idle=idle,
        submitted=None if request is None else request.submitted_entries,
        converted_formats={
            str(step.params.get("source_format"))
            for step in recipe.steps
            if isinstance(step, OpStepSpec)
            and step.kind == ConvertTracksOp.kind
            and step.id not in idle
        },
    )
    unknown_camera = unknown_camera_in_scope(ds, tracks_run_id, narrowing)
    # Read once for every step, since nothing the plan does writes them.
    reads = PlanReads(ds)
    candidates = CameraCandidates(ds, reads)

    def scoped(step_id: str, entries: frozenset[Entry]) -> frozenset[Entry]:
        return _step_target(step_id, entries, step_scopes, held)

    expanded = _expanded_steps(
        ds,
        recipe,
        catalog=catalog,
        request=request,
        narrowing=narrowing,
        intended=frozenset(intended.entries),
        unknown_camera=unknown_camera,
        quarantined=quarantined,
        cameras_named=intended.cameras_named,
        candidates=candidates,
        reading_tracks=(
            unpinned_readers(recipe, None, idle) if tracks_run_id is None else ()
        ),
        scoped=scoped,
    )
    return _StepEntries(
        intended=intended,
        target=frozenset(intended.entries) - quarantined,
        unscoped_writers=unscoped_writers,
        unknown_camera=unknown_camera,
        reads=reads,
        candidates=candidates,
        scoped=scoped,
        expanded=expanded,
        video_tracking_steps=video_tracking_steps(recipe, video_trackers, idle),
    )


def request_expansion(
    ds: Dataset,
    recipe: Recipe,
    request: Request,
    *,
    quarantined: Iterable[Entry],
    catalog: DeclarationCatalog | None = None,
) -> CameraExpansion:
    """Return the expansion that a plan of the submitted *request* walks.

    With the tracks variant that each id reads now, so that a step can check its
    tracks before it resolves any identity. A request that recorded no entries per
    camera is not looked up in the dataset.

    Args:
        ds: The dataset.
        recipe: The document that the request names.
        request: The request.
        quarantined: The entries that the plan leaves out.
        catalog: The declarations of the step types.

    Raises:
        RecordedExpansionUnreadable: *request* recorded no expansion of *recipe*.
    """
    if not request.camera_targets and request.step_executions.keys() <= set(recipe.ids):
        return CameraExpansion(recipe)
    entries = _step_entries(
        ds,
        recipe,
        catalog=declaration_catalog() if catalog is None else catalog,
        request=request,
        narrowing=request.scope,
        tracks_run_id=request.tracks_run_id,
        bind=request.bind,
        served=() if request.applies_request_id is not None else request.pins,
        held=request.stand_ins,
        step_scopes=request.step_scopes,
        quarantined=frozenset(quarantined),
    )
    return entries.expanded.expansion


def _tracks_camera_problems(
    planned: Mapping[str, PlannedStep],
    graph: Recipe,
    expanded: _ExpandedSteps,
    candidates: CameraCandidates,
    *,
    targets: Mapping[str, frozenset[Entry]],
    exempt: Collection[str],
    whole: frozenset[Entry],
    scoped: Covered,
    tracks_run_id: str | None,
    recipe_scoped: Collection[str],
) -> list[Problem]:
    """The problems of the steps naming no variant that have no tracks to read.

    A step of the graph reads the camera that it is planned for, and any other step
    the cameras that the scope names. An entry of which the scope names a camera that
    it does not list has a problem at ``scope`` and no other here. A step with
    cameras of its own also covers the entries of the steps whose rows it joins.

    Args:
        planned: The planned steps.
        graph: The recipe that they are planned from.
        expanded: The expansion and the cameras that the scope names.
        candidates: The variants of each entry.
        targets: The entries of each planned step.
        exempt: The steps that are not executed, which read no tracks.
        whole: The entries that the plan covers, less the quarantined ones.
        scoped: The entries that the step scopes leave a step.
        tracks_run_id: The variant that the request names.
        recipe_scoped: The recipe's steps whose scope came from the recipe.
    """
    expansion = expanded.expansion
    named = {
        entry: cameras
        for entry, cameras in expanded.cameras_named.items()
        if cameras.issubset(expanded.indexed.get(entry, ()))
    }
    origins = expansion.origins()
    readings: list[TracksReading] = []
    per_camera: set[str] = set()
    for step in graph.steps:
        if step.id in exempt:
            continue
        entries = targets[step.id]
        step_id, camera = origins.get(step.id, (step.id, ""))
        if isinstance(step, OpStepSpec):
            cameras = {entry: named[entry] for entry in entries & named.keys()}
            if cameras and _op_reads_unpinned(planned[step.id]):
                where = f"params.{tracks_reference_field(step.kind)}"
                readings.append(TracksReading(step.id, where, cameras))
            continue
        if TRACKS_INPUT not in step.inputs or step.tracks is not None:
            continue
        variant = expansion.pinned_variants.get(step.id, tracks_run_id)
        by_scope = not camera or step_id in expansion.own_cameras
        if not by_scope:
            cameras = {entry: frozenset({camera}) for entry in entries}
        elif camera:
            cameras = {entry: frozenset({camera}) for entry in entries & named.keys()}
            # Without a pin it reads no table.
            variant = variant or ""
            if entries:
                per_camera.add(step_id)
            joined = frozenset(
                entry
                for item in step.inputs
                if isinstance(item, StepRef) and item.step in origins
                for entry in targets[item.step]
            )
            lacking = dict.fromkeys(
                scoped(step.id, joined) - entries, frozenset({camera})
            )
            readings.append(
                TracksReading(step.id, "tracks", lacking, variant, by_scope=False)
            )
        else:
            cameras = {entry: named[entry] for entry in entries & named.keys()}
        readings.append(TracksReading(step.id, "tracks", cameras, variant, by_scope))
    for step_id in sorted(per_camera):
        # No step is planned for a camera without a name.
        nameless = {
            entry: frozenset({""})
            for entry in scoped(step_id, whole) & named.keys()
            if "" in named[entry]
        }
        readings.append(TracksReading(step_id, "tracks", nameless, ""))
    found = tracks_camera_problems(readings, candidates, recipe_scoped=recipe_scoped)
    if not any(problem.where == "scope" for problem in expansion.problems):
        reported = {problem.step for problem in found}
        found += [
            Problem(
                step_id, "tracks", _unsettled_message(step_id, unsettled, recipe_scoped)
            )
            for step_id, unsettled in expansion.unsettled.items()
            if step_id not in reported
            and step_id not in exempt
            and not planned[step_id].emptied
        ]
    return found


def _unsettled_message(
    step_id: str, unsettled: UnsettledVariant, recipe_scoped: Collection[str]
) -> str:
    """Why *step_id* has no one variant, naming the recipe's scope where it has one.

    Where the entries hold several variants, the reason offers a step scope, which
    would replace a scope of the recipe.
    """
    if not unsettled.variants:
        return unsettled.because
    remark = recipe_scope_remark([split_step_id(step_id)[0]], recipe_scoped)
    return f"{unsettled.because}.{remark}" if remark else unsettled.because


def _expansion_awaited(
    expanded: _ExpandedSteps, lost: Mapping[str, frozenset[Entry]]
) -> dict[str, frozenset[Entry]]:
    """The entries of *lost* that each id with entries of its own covers.

    Those of an expanded step by its cameras, and those of a step that takes its
    entries from views by those of the steps that it reads. The tracks index is no
    source: a camera not tracked yet would look like one that an entry does not
    have.
    """
    if not lost or not expanded.ids:
        return {}
    awaited = expansion_targets(
        expanded.expansion,
        frozenset[Entry]().union(*lost.values()),
        expanded.entry_cameras,
        track_again=frozenset(),
        cameras_named=expanded.cameras_named,
    )
    return {step_id: awaited[step_id] for step_id in expanded.ids | expanded.view_fed}


def _unplanned_camera_problems(
    ds: Dataset,
    expanded: _ExpandedSteps,
    lost: Mapping[str, frozenset[Entry]],
    unnamed: Mapping[str, UnnamedFiles],
    scoped: Covered,
    *,
    awaited: Mapping[str, frozenset[Entry]],
    narrowing: Scope | None,
    step_scopes: Mapping[str, Scope],
    held: Collection[str],
    recipe_scoped: Collection[str],
) -> list[Problem]:
    """A problem at each expanded step that never covers an unconverted entry.

    A request records the entries of each planned id. An entry that is converted later
    and that no id has would be left out, which no status reports. These are the
    entries of *lost* with a camera that a tracking step is not planned for, those that
    no id of a feature step awaits, and the ones that only reading a file of *unnamed*
    lists.

    Args:
        ds: The dataset.
        expanded: The steps, with the entries of each.
        lost: The entries that each conversion has yet to convert.
        unnamed: The files of each conversion that name no sequence.
        scoped: The entries that the step scopes leave a step.
        awaited: The entries of *lost* that each id covers (:func:`_expansion_awaited`).
        narrowing: The scope of the plan.
        step_scopes: The step scopes, keyed as written.
        held: The ids that take no step scope (:func:`~.step_ids.held_ids`).
        recipe_scoped: The recipe's steps whose scope came from the recipe.
    """
    if not expanded.entry_cameras or not (lost or unnamed):
        # A submitted request keeps its steps, whatever the dataset gained since, and
        # its expansion reads no cameras.
        return []
    expansion = expanded.expansion
    pending = sorted(frozenset[Entry]().union(*lost.values()))
    # The media index lists no camera of media without a name, which has one. Reading
    # the media is slow, so it is read only where it can decide.
    filmed = (
        media_universe(ds)
        if unnamed or not expanded.entry_cameras.keys() >= set(pending)
        else frozenset[Entry]()
    )
    cameras_of = dict.fromkeys(filmed, ("",)) | dict(expanded.entry_cameras)
    # A converted table names no camera. One of an entry of several cameras leaves a
    # step that reads whatever tracks there are without a variant per camera.
    reads_any = any(
        isinstance(step, FeatureStepSpec)
        and expansion.origins().get(step.id, ("", ""))[0] in expansion.own_cameras
        for step in expansion.recipe.steps
    )
    found: list[Problem] = []
    for step in expansion.recipe.steps:
        step_id, _ = expansion.origins().get(step.id, ("", ""))
        planned_ids = expansion.planned_ids(step_id) if step_id else ()
        if (
            not planned_ids
            or step.id != planned_ids[0]
            or step_id not in expansion.own_cameras
        ):
            continue
        covered = frozenset(
            entry
            for name in planned_ids
            for entry in (*expanded.intended[name], *awaited.get(name, ()))
        )
        convertible: list[Entry] = []
        kept_out: list[Entry] = []
        lacking: list[str] = []
        left = scoped(step_id, frozenset(pending)) - covered
        for entry in pending:
            cameras = cameras_of.get(entry, ())
            several = len(cameras) > 1
            if isinstance(step, OpStepSpec):
                named = [
                    entry_token(*entry) + (f" of camera {name!r}" if several else "")
                    for name in cameras
                    if name in expanded.cameras_named.get(entry, cameras)
                    and (
                        wanted := expanded_step_id(step_id, name)
                        if several
                        else step_id
                    )
                    not in planned_ids
                    and scoped(wanted, frozenset({entry}))
                ]
            else:
                named = [entry_token(*entry)] if entry in left else []
            if named:
                lacking.extend(named)
                (kept_out if several and reads_any else convertible).append(entry)
        scopes = (narrowing, step_scope_of(step_scopes, step_id, held=held))
        reach = filmed - covered
        for scope in scopes:
            reach = narrow_to_step_scope(reach, scope)
        # A file adds nothing to a tracking step that has all media.
        files = {
            name: count
            for name, held in unnamed.items()
            if (reach or not isinstance(step, OpStepSpec))
            and (count := _files_beyond(held, scopes, covered))
        }
        if not lacking and not files:
            continue
        without = [listed(lacking, MISSING_SAMPLE)] if lacking else []
        if files:
            count = sum(files.values())
            verb = "names" if count == 1 else "name"
            without.append(
                f"the entries of {counted(count, 'raw file')} that {verb} no sequence"
            )
        converting = sorted(files.keys() | (lost.keys() if lacking else set()))
        have = "has" if len(converting) == 1 else "have"
        remedies = _conversion_remedies(
            step_id,
            convertible,
            kept_out,
            has_files=bool(files),
            converters=[
                name for name, held in sorted(lost.items()) if held & set(kept_out)
            ],
            readers=sorted(
                {
                    expansion.origins().get(child.id, (child.id, ""))[0]
                    for child in expansion.recipe.steps
                    if not {
                        *read_by_entry(child),
                        *(
                            read.parent
                            for read in _entry_parents(child, expanded.view_fed)
                        ),
                    }.isdisjoint(planned_ids)
                }
            ),
            recipe_scoped=recipe_scoped,
        )
        found.append(
            Problem(
                step.id,
                "scope",
                f"step {step_id!r} is planned for the cameras of the converted "
                f"entries, and has no step for {and_listed(without)}, which "
                f"{and_listed([repr(name) for name in converting])} {have} yet to "
                f"convert. {remedies}",
            )
        )
    return found


def _two_variant_problems(
    graph: Recipe,
    catalog: DeclarationCatalog,
    expanded: _ExpandedSteps,
    given: Mapping[str, frozenset[Entry]],
    scoped: Covered,
    *,
    targets: Mapping[str, frozenset[Entry]],
    converted_before: Callable[[], frozenset[Entry]],
    with_video: Callable[[], frozenset[Entry]],
    exempt: Collection[str],
    recipe_scoped: Collection[str],
) -> list[Problem]:
    """A problem at each step that will find two tracks variants of an entry.

    A conversion and a tracker that both give an entry tracks leave it two variants,
    which a step naming none cannot choose between. The conversion is a step of the
    recipe or one that ran earlier. Where the conversion has yet to convert the
    entry, or the tracker to track it, no table shows this to the checks of the
    tracks index, and the step would be refused only after they ran.

    Every executed step that reads the tracks naming no variant is reported, wherever
    it stands among the two and whatever its step scope: its identity covers the
    variant of every entry of the dataset, so it is refused at the latest when the
    run is read back.

    Args:
        graph: The steps as they run, one per camera where the plan expands them.
        catalog: The declarations of the step kinds.
        expanded: The steps, with the entries of each.
        given: The entries that each conversion gives tracks, converted or not.
        scoped: The entries that the step scopes leave a step.
        targets: The entries of each planned step.
        converted_before: The entries that hold a converted table already, read
            from the tracks index only where a tracker runs beside a reader.
        with_video: The entries that have a video to track, read from the media
            index only where a tracker and a conversion share an entry.
        exempt: The steps that do not run.
        recipe_scoped: The recipe's steps whose scope came from the recipe.
    """
    # Imported here, because step_preflight imports this module.
    from .step_preflight import unpinned_readers

    # A step that the expansion pins to a camera's variant counts too: once the
    # conversion has run, the entry no longer splits into its cameras.
    readers = unpinned_readers(graph, None, exempt)
    if not readers:
        return []
    origins = expanded.expansion.origins()
    converted: dict[str, frozenset[Entry]] = {}
    tracked: dict[str, frozenset[Entry]] = {}
    for step in graph.steps:
        name = origins.get(step.id, (step.id, ""))[0]
        if step.id in given:
            converted[name] = given[step.id]
        elif (
            isinstance(step, OpStepSpec)
            and step.id not in exempt
            and catalog.entries[step.kind].produces.writes_tracks
            and catalog.entries[step.kind].consumes.reads_media
            and step.params.get("convert_to_tracks") is not False
        ):
            made = scoped(name, targets[step.id])
            tracked[name] = tracked.get(name, frozenset()) | made
    made_by_trackers = frozenset[Entry]().union(*tracked.values())
    if not made_by_trackers:
        return []
    by_steps = frozenset[Entry]().union(*converted.values())
    both = (by_steps | converted_before()) & made_by_trackers
    if both:
        both &= with_video()
    if not both:
        return []
    converters = sorted(key for key, held in converted.items() if held & both)
    trackers = sorted(key for key, held in tracked.items() if held & both)
    entries = listed([entry_token(*entry) for entry in sorted(both)], MISSING_SAMPLE)
    # An entry that no conversion step gives tracks was converted earlier.
    earlier = bool(both - by_steps)
    conversions = and_listed(
        [
            *(repr(step_id) for step_id in converters),
            *(["an earlier conversion"] if earlier else []),
        ]
    )
    # A converted table names no camera, so beside one a step cannot read the
    # cameras of an entry apart. Only the tracker's variant can be named then.
    several = any(len(expanded.entry_cameras.get(entry, ())) > 1 for entry in both)
    found: dict[str, Problem] = {}
    for step_id in readers:
        name = origins.get(step_id, (step_id, ""))[0]
        if earlier:
            references = " or ".join(repr(key) for key in trackers)
            named = and_listed([repr(key) for key in trackers])
            remedy = (
                f"Give {name!r} a `tracks` reference to {references}, or leave "
                f"{entries} out of {named} with a step scope on {named}."
                f"{recipe_scope_remark(trackers, recipe_scoped)}"
            )
        elif several:
            references = " or ".join(repr(key) for key in trackers)
            remedy = f"Give {name!r} a `tracks` reference to {references}."
        else:
            references = " or ".join(repr(key) for key in (*trackers, *converters))
            remedy = (
                f"Give {name!r} a `tracks` reference to {references}, or leave "
                f"{entries} out of {conversions} with a step scope on {conversions}, "
                "dropping a conversion that then converts nothing."
                f"{recipe_scope_remark(converters, recipe_scoped)}"
            )
        _ = found.setdefault(
            name,
            Problem(
                step_id,
                "tracks",
                f"step {name!r} reads the tracks naming no variant, and {conversions} "
                f"and {and_listed([repr(key) for key in trackers])} both give tracks "
                f"to {entries}. An entry with two variants cannot be read without "
                f"naming one. {remedy}",
            ),
        )
    return list(found.values())


def _conversion_remedies(
    step_id: str,
    convertible: Sequence[Entry],
    kept_out: Sequence[Entry],
    *,
    has_files: bool,
    converters: Sequence[str],
    readers: Sequence[str],
    recipe_scoped: Collection[str],
) -> str:
    """What lets a request of *step_id* cover or leave out what it would miss.

    Args:
        step_id: The recipe's step.
        convertible: The entries that a conversion of their own gives a step.
        kept_out: The entries that no step can read once they are converted.
        has_files: Whether files without a sequence name are to be converted too.
        converters: The conversions of *kept_out*.
        readers: The steps that read *step_id*.
        recipe_scoped: The recipe's steps whose scope came from the recipe.
    """
    first, out = "the raw files", "entries"
    if kept_out:
        some = listed([entry_token(*entry) for entry in convertible], MISSING_SAMPLE)
        nameless = "the raw files without a sequence name"
        files = [f"the raw files of {some}"] if convertible else []
        entries = [some] if convertible else []
        if has_files:
            files.append(nameless)
            entries.append(f"the entries of {nameless}")
        first = f"{and_listed(files)} alone"
        out = f"{and_listed(entries)} instead"
    remedies: list[str] = []
    if convertible or has_files:
        remedies.append(
            f"Convert {first} in a request of their own, and then plan this one again. "
            f"To leave out {out}, give a step scope on {step_id!r} and on each step "
            f"that reads it.{recipe_scope_remark([step_id, *readers], recipe_scoped)}"
        )
    if kept_out:
        those = listed([entry_token(*entry) for entry in kept_out], MISSING_SAMPLE)
        named = and_listed([repr(name) for name in converters])
        remedies.append(
            f"A converted table names no camera, so leave {those} out of {named} with "
            f"a step scope, or drop that step if it converts nothing else."
            f"{recipe_scope_remark(converters, recipe_scoped)}"
        )
    return " ".join(remedies)


def _files_beyond(
    files: UnnamedFiles, scopes: Iterable[Scope | None], covered: frozenset[Entry]
) -> int:
    """How many of *files* can hold an entry of all *scopes* that is not *covered*."""
    selected = frozenset(files.groups)
    for scope in scopes:
        named = None if scope is None else scope.entry_pairs
        if named is not None and named <= covered:
            return 0
        selected &= files.selected(scope)
    return len(selected)


def _scope_that_emptied(
    step: Step, scoped_entries: frozenset[Entry], scoped_out: Mapping[str, str]
) -> str | None:
    """The step whose step scope left *step* no entry, ``None`` for a quarantine.

    *step* itself where its scope selects none of its entries (*scoped_entries*).
    An op that takes no entry is emptied by what emptied a step that it reads.
    """
    if isinstance(step, OpStepSpec) and plans_without_scope(step.kind):
        causes = (scoped_out.get(parent) for parent in data_parents(step))
        return next((cause for cause in causes if cause is not None), None)
    return None if scoped_entries else step.id


def _emptied_parent_problems(
    graph: Recipe,
    plan: Plan,
    scoped_out: Mapping[str, str],
    refused: Collection[str],
) -> list[Problem]:
    """A problem at each read of a step that a step scope left without an entry.

    Such a step names no run. :func:`_input_coverage_problems` reports a reader of
    it through ``inputs`` or ``tracks``, by the entries that the reader covers.
    This function reports the reads that have no such entry: a params reference,
    and one of several stacked inputs, whose entries can all be in the others.
    *scoped_out* names the step whose scope emptied each step, and *refused* the
    steps whose views cannot be read, which get no problem at them here.
    """
    if not scoped_out:
        return []
    # Imported here, because step_preflight imports this module.
    from .step_preflight import emptied_parent_message, emptied_parents

    found: list[Problem] = []
    for planned in plan.steps:
        if planned.unread:
            continue
        for parent in emptied_parents(plan, planned):
            cause = scoped_out.get(parent)
            scope = None if cause is None else plan.step_scope(cause)
            if cause is None or scope is None:
                continue
            narrowing = step_scope_keys(
                plan.step_scopes, cause, held=held_ids(plan.bound, plan.pinned)
            )
            sites = [
                f"params.{field_name}"
                for field_name, ref in params_step_refs(
                    graph.step(planned.step_id).params
                ).items()
                if parent in referenced_step_ids(ref)
                and not (planned.step_id in refused and ref.cameras is not None)
            ]
            if parent in planned.stacked_parents:
                sites.append("inputs")
            keys = and_listed([repr(k) for k in narrowing])
            recipe_step = split_step_id(cause)[0]
            phrase = plan.scope_notes.phrases.get(recipe_step)
            # The keys that a caller gave, which alone a caller can widen.
            given = [k for k in narrowing if phrase is None or k != recipe_step]
            if given:
                widened = and_listed([repr(k) for k in given])
                way_out = (
                    f"The step scope of {keys}, {_scope_summary(scope)}, selects none "
                    f"of the entries of {parent!r}. Narrow {planned.step_id!r} to the "
                    f"same scope, or widen the scope of {widened}"
                )
            else:
                reader = split_step_id(planned.step_id)[0]
                way_out = (
                    f"The recipe scopes {recipe_step!r} to {phrase}, which leaves "
                    f'{parent!r} no entry. Change the "scope" of {recipe_step!r} or '
                    f"of {reader!r} in the recipe"
                )
            message = f"{emptied_parent_message(planned.step_id, parent)} {way_out}"
            found.extend(Problem(planned.step_id, where, message) for where in sites)
    return found


def _fits_under_a_tag(
    recipe: Recipe,
    step_ids: Iterable[str],
    planned: Mapping[str, PlannedStep],
    expansions: Mapping[str, tuple[str, ...]],
) -> frozenset[str]:
    """The steps of *step_ids* whose recipe scope names a tag and that fit.

    A step bound or pinned on every planned id is not among *step_ids*.
    """
    found: set[str] = set()
    for step_id in step_ids:
        scope = recipe.step(step_id).scope
        if (
            scope is not None
            and scope.sequence_tags is not None
            and any(planned[name].fits for name in expansions.get(step_id, (step_id,)))
        ):
            found.add(step_id)
    return frozenset(found)


def _locked_steps(
    expansion: CameraExpansion, locked: tuple[str, ...], steps: Sequence[PlannedStep]
) -> tuple[str, ...]:
    """The planned ids of the *locked* steps of the recipe, in the order of *steps*."""
    if not expansion.cameras:
        return locked
    kept = {name for step_id in locked for name in expansion.planned_ids(step_id)}
    return tuple(step.step_id for step in steps if step.step_id in kept)


def _plan_step(
    ds: Dataset,
    recipe: Recipe,
    step: Step,
    *,
    catalog: DeclarationCatalog,
    inv: DatasetInventory,
    target: frozenset[Entry],
    bind: Mapping[str, BoundRef],
    resolved: Mapping[str, ResolvedStep],
    planned: Mapping[str, PlannedStep],
    recorded: Mapping[str, str],
    problems: list[Problem],
    remainders: dict[str, ConversionRemainder],
    reads: PlanReads,
    deferred_by: str | None = None,
    tracks_run_id: str | None = None,
    labels_run_ids: Mapping[str, str] | None = None,
    ambiguous_labels: dict[str, AmbiguousLabelsVariant] | None = None,
    pinned_inv: DatasetInventory | None = None,
    pair_read: PairRead | None = None,
    tags: _TagSource,
    scorings: _ScoringSource,
    levels: _InputLevels,
    variants: _PlannedVariants,
    asks_currency: bool = True,
    scoped: _ScopedConversion | None = None,
    emptied: bool = False,
    unread: bool = False,
    scope_selects_none: bool = False,
    unsettled: UnsettledVariant | None = None,
    refused_views: str | None = None,
    unresolved_scope: str | None = None,
    pinned_ids: Collection[str] = (),
    cameras_named: Mapping[Entry, frozenset[str]],
    view_fed: Collection[str],
) -> PlannedStep:
    """Resolve one step against everything the walk has already established.

    What resolving its identity refuses in the step is added to *problems*.
    A ``convert-tracks`` step records the remainder it measured in *remainders*,
    under its id.
    *reads* holds the index reads that every step of the plan shares.
    A feature step that *bind* names is the run it pins (:func:`_bound_step`).
    *tracks_run_id* is the variant a feature step reads when it reads the
    tracks without a ``tracks`` reference.
    *labels_run_ids* names the variant of each label kind that a feature step
    reads when its labels name no conversion step. An entry of two variants
    that a step meets with none named is recorded in *ambiguous_labels*, under
    the step's id.
    *deferred_by* names the conversion step that writes the dataset's first
    tracks, when this graph has one. The entries of a step whose identity
    covers its scope are not known before that step runs, so such a step is
    left unresolved rather than named over no entries.
    *pinned_inv* is given for a step the request pins, as an unscoped view of
    the feature runs. The step reads complete over *target* when its pinned
    run has finished (:func:`~.pins.pinned_run_complete`), and is asked for
    no entries.
    *pair_read* is the rows the step reads of a pair table, from
    :func:`~.validate.pair_rules`. A resolved ``once`` enters its params.
    *tags* is the tag table that every step reading it is planned from.
    *scorings* holds the revisions of the scorings that every step reading them is
    planned from, and *levels* the entity level of each step's output.
    *asks_currency* is whether an op step is asked about its written tables
    (:func:`_op_currency`).
    *scoped* is what the step's scope makes of a ``convert-tracks`` step
    (:func:`_scoped_conversion`), ``None`` for any other step and for a
    conversion no scope narrows.
    *emptied* says that every entry of the step is left out. Its identity is left
    unresolved, since resolving it over no entry would read the whole dataset. So is
    that of a step with an *unsettled* tracks variant, that of one with
    *refused_views*, the reason it cannot read its cameras, and that of a step with
    an *unresolved_scope*, which says why its recipe scope did not resolve. *unread*
    says that no executed step reads it. *scope_selects_none* says that its step
    scope selects no entry, which leaves a ``scope_dependent`` step with no
    *recorded* run no run id: an id over no entry names no run.
    *cameras_named* are the cameras that the scope names of each entry
    (:func:`_op_scope`).
    *pinned_ids* are the steps the request pins, this one or another. *view_fed*
    are the steps that take their entries from views.
    """
    pairs: Literal["once"] | None = "once" if pair_read == "once" else None
    declared = catalog[step.feature if isinstance(step, FeatureStepSpec) else step.kind]
    parents = parents_of(recipe, step.id)
    bound = bind.get(step.id)
    if bound is not None and isinstance(step, FeatureStepSpec):
        return _bound_step(
            ds,
            recipe,
            step,
            bound,
            inv=inv,
            target=target,
            resolved=resolved,
            parents=parents,
            declared=declared,
            view_fed=view_fed,
            scorings=scorings,
            reads=reads,
        )

    inherited = _inherited_deferral(step, planned)
    if (
        inherited is None
        and deferred_by is not None
        and isinstance(step, OpStepSpec)
        and not plans_without_scope(step.kind)
    ):
        # Before the op is asked for an identity: a scoped op over the empty
        # target is refused by its scope check, or names its run from an index
        # with no rows yet.
        inherited = _awaiting_entries(deferred_by)
    if emptied:
        inherited = IdentityUnresolved(
            step=step.id, because="every one of its entries is left out"
        )
    elif unsettled is not None and inherited is None:
        inherited = IdentityUnresolved(step=step.id, because=unsettled.because)
    elif refused_views is not None and inherited is None:
        inherited = IdentityUnresolved(step=step.id, because=refused_views)
    elif unresolved_scope is not None and inherited is None:
        inherited = IdentityUnresolved(step=step.id, because=unresolved_scope)
    if inherited is not None:
        # Short-circuited rather than resolved and then overwritten, and the
        # difference is not tidiness. A step whose input identity is unknown has
        # an unknown identity; asking it anyway means asking an op to resolve a
        # model reference that is still the empty string, or a feature to pin an
        # input from whatever the dataset happens to hold -- the first raises out
        # of a path that has nothing to do with this graph, and the second
        # silently answers a question nobody asked.
        resolution = _Resolution(
            step=_unresolved(
                step,
                target,
                recipe,
                resolved,
                tracks_run_id=tracks_run_id,
                pairs=pairs,
                scoped=scoped,
                cameras_named=cameras_named,
            )
        )
        base = replace(resolution.step, reason=inherited)
        if pinned_inv is not None:
            # A pinned step serves its run whatever stands above it.
            base = _as_recorded(base, recorded.get(step.id, ""))
        if isinstance(step, FeatureStepSpec):
            # What the class declares, since the feature is not built: a fitter
            # given a field of its ``fitted_model_fields`` applies it, and the
            # others fit. Left at the default, the cross-validation gap of a
            # classifier whose upstream has not run would go unchecked until its
            # step ran and was refused.
            # ``deferred_fit_cautions`` asks a step for both.
            fits, scope_dependent = declared_fit(step.feature, step.params, declared)
            base = replace(
                base,
                fits=fits,
                scope_dependent=scope_dependent,
                temporal_reach=_reach_of(step, resolution),
            )
    elif isinstance(step, OpStepSpec):
        resolution = _resolve_op_step(
            ds,
            recipe,
            step,
            target=target,
            resolved=resolved,
            scoped=scoped,
            cameras_named=cameras_named,
        )
        problems.extend(resolution.problems)
        base = resolution.step
    else:
        resolution = _resolve_feature_step(
            ds,
            recipe,
            step,
            target=target,
            resolved=resolved,
            reads=reads,
            tracks_run_id=tracks_run_id,
            labels_run_ids=labels_run_ids or {},
            pinned=pinned_inv is not None,
            unchecked_models=_models_to_fit(step, bind=bind, pins=pinned_ids),
            unread=unread,
            pairs=pairs,
            tags=tags,
            scorings=scorings,
            levels=levels,
            variants=variants,
        )
        problems.extend(resolution.problems)
        if resolution.ambiguous_labels is not None and ambiguous_labels is not None:
            ambiguous_labels[step.id] = resolution.ambiguous_labels
        base = replace(
            resolution.step,
            scope_dependent=resolution.scope_dependent,
            fits=resolution.fits,
            temporal_reach=_reach_of(step, resolution),
        )
        if (
            deferred_by is not None
            and resolution.scope_dependent
            and base.run_id is not None
        ):
            # Its identity covers entries that only the conversion will name.
            # A scope-free feature keeps its identity, which the minted tracks
            # variant decides.
            base = replace(
                base, run_id=None, artifact=None, reason=_awaiting_entries(deferred_by)
            )
        base = _as_recorded(base, recorded.get(step.id, ""))

    # A step that already ran keeps the run it recorded, which later steps read.
    if (
        scope_selects_none
        and not recorded.get(step.id)
        and _covers_its_entries(step, base)
    ):
        reason = IdentityUnresolved(
            step=step.id, because="its step scope selects no entry"
        )
        base = replace(base, run_id=None, artifact=None, reason=reason)

    view = coverage_against(inv, base.artifact, target)
    if isinstance(step, OpStepSpec) and step.kind == ConvertTracksOp.kind:
        view, remainder = conversion_view(ds, step.params, base, inv, view)
        if remainder is not None:
            remainders[step.id] = remainder
    if isinstance(step, OpStepSpec) and step.kind == ConvertLabelsOp.kind:
        view = _label_conversion_view(ds, step, base, inv, view)
    if isinstance(step, OpStepSpec) and asks_currency:
        base, view = _op_currency(ds, step, base, view)
    pinned = _pinned_view(pinned_inv, base.artifact, target)
    if pinned is not None:
        view = pinned
    record = _feature_record(
        pinned_inv if pinned is not None and pinned_inv is not None else inv,
        base.artifact,
    )
    if record is not None:
        view = _over_revisions_read(
            view, record, resolution.labels_sources, scorings, reads
        )
        if pinned is None:
            status = reclassify(replace(record, drift=view.drift), view.coverage)
            view = replace(view, status=status)
    return replace(
        base,
        parents=parents,
        data_parents=data_parents(step),
        status_parents=_status_parents(step, parents, view_fed),
        stacked_parents=_stacked_parents(step, declared),
        lane=lane_for(declared, step.params),
        spec=replace(
            base.spec,
            entries=Scope()
            if pinned is not None
            else _as_indexed(
                ds,
                step,
                _entries_for(
                    step,
                    resolution,
                    target,
                    view,
                    scoped,
                    cameras_named=cameras_named,
                ),
            ),
        ),
        selected_entries=() if scoped is None else tuple(sorted(scoped.selected)),
        coverage=view.coverage,
        status=view.status,
        drift=view.drift,
        refit=view.refit_wire,
        finished=view.finished,
        reason=_reason_for(
            base,
            # A step that computes nothing holds back none that is only ordered
            # after it.
            tuple(
                parent
                for parent in parents
                if parent in data_parents(step) or not planned[parent].emptied
            ),
            planned,
            view,
            kind=base.kind,
        ),
        pairs=pair_read,
    )


def _covers_its_entries(step: Step, planned: PlannedStep) -> bool:
    """Whether the identity of *step* covers the set of entries it is planned over."""
    if isinstance(step, FeatureStepSpec):
        return planned.scope_dependent
    op_cls = op_class_for_kind(step.kind)
    return op_cls is not None and op_cls.scope_dependent


def _feature_record(inv: DatasetInventory, ref: ArtifactRef | None) -> AnyRecord | None:
    """The record of the feature run *ref*, ``None`` for any other artifact."""
    return inv.record(ref) if isinstance(ref, FeatureRunRef) else None


def _over_revisions_read(
    view: ArtifactView,
    record: AnyRecord,
    labels: Mapping[str, ResolvedLabelsSource],
    scorings: _ScoringSource,
    reads: PlanReads,
) -> ArtifactView:
    """*view* with the drift of its run over the revisions that the step reads.

    An inventory compares each run with the latest revision, because it names no
    other. The run of a step that reads an older revision or a payload is compared
    with that one, by the calls that the inventory measures with.

    Args:
        view: The step's view, whose drift and refit are the inventory's.
        record: The record of the step's run.
        labels: The labels sources that the step resolved, by params field. Empty for
            a bound step and a step without an identity.
        scorings: The revisions and payloads that the plan is given.
        reads: The index reads that every step of the plan shares. The run is measured
            on their dataset, which leaves out a link whose path holds another one.

    Returns:
        The view with the measured drift and refit. *view* itself for a run that read
        no revision, and where nothing names another revision than the latest.
    """
    read = None if record.params is None else record.params.behavior_composition_read()
    if read is None:
        return view
    shared = reads.drift_reads()
    ds = shared.dataset
    behavior_now = recorded_cells_now(ds, read, labels.values(), scorings.stand_in)
    if behavior_now is None:
        return view
    name, run_id, params = record.name, record.run_id, record.params
    fit = fit_drift(ds, name, run_id, params, shared, behavior_now=behavior_now)
    refit = fit if fit is not None and fit.drifted else None
    drift = drifted_entries(
        ds, name, run_id, params, shared, refit is not None, behavior_now=behavior_now
    )
    return replace(view, drift=drift, refit=refit)


def _bound_step(
    ds: Dataset,
    recipe: Recipe,
    step: FeatureStepSpec,
    bound: BoundRef,
    *,
    inv: DatasetInventory,
    target: frozenset[Entry],
    resolved: Mapping[str, ResolvedStep],
    parents: tuple[str, ...],
    declared: Declaration,
    view_fed: Collection[str],
    scorings: _ScoringSource,
    reads: PlanReads,
) -> PlannedStep:
    """The record of a feature step that the submission binds to a run.

    The step is the pinned run and is never executed: its ``run_id`` and
    storage are the bind's, its status is :data:`~.model.BOUND_STATUS`, it fits
    nothing and is asked for no entry. Its coverage is the pinned run's over
    the step's target, which the steps that read it entry by entry are asked to
    find whole. Its spec is the one the step would run, so its storage name is
    the one :func:`_bind_problems` compares the bind's with. Its reach is
    ``undeclared``, because the params of the pinned run are not the recipe's. Its
    drift is measured from what the pinned run recorded, over the revisions and
    payloads of *scorings* (:func:`_over_revisions_read`).
    """
    spec = resolve_step_spec(recipe, step.id, resolved)
    pinned = FeatureRunRef(name=bound.feature, run_id=bound.run_id)
    view = coverage_against(inv, pinned, target)
    record = inv.record(pinned)
    if record is not None:
        view = _over_revisions_read(view, record, {}, scorings, reads)
    return PlannedStep(
        step_id=step.id,
        kind="feature",
        runs=step.feature,
        spec=spec,
        lane=lane_for(declared, step.params),
        parents=parents,
        status_parents=_status_parents(step, parents, view_fed),
        stacked_parents=_stacked_parents(step, declared),
        run_id=bound.run_id,
        storage_name=bound.feature,
        artifact=pinned,
        coverage=view.coverage,
        drift=view.drift,
        refit=view.refit_wire,
        status=BOUND_STATUS,
        finished=view.finished,
    )


def _planned_views(graph: Recipe) -> dict[str, dict[str, ViewSource]]:
    """What each step of *graph* that reads several cameras reads of each camera.

    A rewritten reference names the planned step of each camera, and a literal
    mapping the variant or the run (:func:`~.joined_cameras.viewed_sources`). A
    reference that the plan could not resolve has no views here.
    """
    return {
        step.id: viewed_sources(step)
        for step in graph.steps
        if isinstance(step, FeatureStepSpec)
        and views_params("feature", step.feature, step.params)
    }


def _planned_frame_cameras(
    planned: Mapping[str, PlannedStep], views: Collection[str]
) -> dict[str, str]:
    """The frame camera of each planned step of *views* whose feature states one.

    Read from the params that the step is written with
    (:func:`~.._views.written_frame_camera`), so a step that cannot be built yet, such
    as one over a tracker without an identity, states it too.
    """
    cameras: dict[str, str] = {}
    for step_id in views:
        if step_id not in planned:
            continue
        spec = planned[step_id].spec
        feature_class = feature_class_for_slug(spec.feature)
        if feature_class is None:
            continue
        camera = written_frame_camera(feature_class, spec.params)
        if camera is not None:
            cameras[step_id] = camera
    return cameras


def _planned_run_references(
    graph: Recipe, planned: Mapping[str, PlannedStep]
) -> dict[str, dict[str, ReferredTable]]:
    """The run that each run reference of each planned definition names.

    In topological order of *graph*, the fields of a step in name order. ``model``
    is left out, because a fit is applied and not looked up. So is a reference that
    the plan could not resolve.
    """
    found: dict[str, dict[str, ReferredTable]] = {}
    for step in topological_order(graph):
        if not isinstance(step, FeatureStepSpec) or step.id not in planned:
            continue
        slug = planned[step.id].spec.feature
        if not is_definition_slug(slug):
            continue
        references = params_step_refs(step.params)
        for field_name in sorted(run_reference_fields(slug) - {MODEL_FIELD}):
            reference = references.get(field_name)
            if reference is not None:
                if reference.step in planned:
                    named = ViewedStep(reference.step)
                    found.setdefault(step.id, {})[field_name] = named
                continue
            match step.params.get(field_name):
                case {"feature": str(storage), "run_id": str(run_id)}:
                    found.setdefault(step.id, {})[field_name] = (storage, run_id)
                case _:
                    pass
    return found


def _recorded_view_levels(
    ds: Dataset, catalog: DeclarationCatalog, views: Mapping[str, dict[str, ViewSource]]
) -> dict[tuple[str, str], EntityLevel]:
    """The level of each stored run that *views* read, keyed by storage and run id.

    A run of a feature that emits ``as-input`` has the level of what it read
    first, which its ``params.json`` records. A run whose level those records do
    not give is left out.
    """
    levels: dict[tuple[str, str], EntityLevel] = {}
    for sources in views.values():
        for source in sources.values():
            if not isinstance(source, tuple):
                continue
            level = _recorded_level(ds, catalog, source)
            if level is not None:
                levels[source] = level
    return levels


def _recorded_level(
    ds: Dataset, catalog: DeclarationCatalog, run: tuple[str, str]
) -> EntityLevel | None:
    """The level of the stored *run*, followed through the inputs it recorded."""
    declared = catalog.get(feature_slug_of(run[0]))
    if declared is None:
        return None
    if declared.emits != "as-input":
        return resolve_emits(declared.emits, [])
    params = read_linked_run_params(ds, *run).params
    sources = () if params is None else params.input_sources()
    if not sources:
        return None
    first = sources[0]
    if first == TRACKS_INPUT:
        return TRACKS_DECLARATION.produces.level
    return _recorded_level(ds, catalog, first)


def _bind_problems(
    ds: Dataset,
    steps: Mapping[str, Step],
    expansions: Mapping[str, tuple[str, ...]],
    planned: Mapping[str, PlannedStep],
    bind: Mapping[str, BoundRef],
    *,
    cameras: Mapping[str, str],
    joined: JoinedCameras,
) -> list[Problem]:
    """What is wrong with the binds of a plan, at ``bind.<id>``.

    A bind replaces its step with the run it names, so it must name a step of
    the recipe (a problem at ``bind``, the key quoted), and the run must be one
    that step could have written: an op step cannot be bound, the bind's storage
    must be the step's own output storage, and the run must exist in this
    dataset or one it links. A run is of one camera, so the bind of a step of
    *expansions* names one of its planned ids. Its tracks must be of the camera that
    *cameras* gives the id, unless *joined* knows none of them. A step that runs checks
    its own bind through the plan it makes, so a request submitted before a check
    existed is refused when it runs. *steps* are those that a key can name, the
    recipe's and the planned ones.
    """
    found: list[Problem] = []
    for step_id in sorted(bind):
        step = steps.get(step_id)
        bound = bind[step_id]
        if step is None:
            # At ``bind``, with the key quoted in the message alone: a key that
            # names no step is any string, and a refusal prints ``where`` as is.
            message = (
                f"bind {step_id!r} names no step of the recipe"
                + unknown_camera_hint(step_id, expansions)
            )
            found.append(Problem("", "bind", message))
            continue
        where = f"bind.{step_id}"
        if isinstance(step, OpStepSpec):
            message = (
                f"{step.kind} is an op step, and only a feature step can be bound "
                f"to a run"
            )
            found.append(Problem(step_id, where, message))
            continue
        if step_id in expansions:
            message = bare_id_message("bind", "bind", step_id, expansions[step_id])
            found.append(Problem(step_id, where, message))
            continue
        own = planned[step_id].spec.storage_name
        if bound.feature != own:
            message = (
                f"binds this step to a run of {bound.feature!r}, and the step "
                f"writes {own!r}. A bind replaces the step with a run it could "
                f"have written"
            )
            found.append(Problem(step_id, where, message))
            continue
        if not feature_run_roots(ds, bound.feature, bound.run_id):
            message = (
                f"binds this step to run {bound.run_id!r} of {bound.feature!r}, "
                f"which this dataset does not hold"
            )
            found.append(Problem(step_id, where, message))
            continue
        camera = cameras.get(step_id, "")
        others = _bound_cameras(joined, step_id) - {camera}
        if camera and others:
            message = (
                f"binds this step, which is of camera {camera!r}, to run "
                f"{bound.run_id!r} of {bound.feature!r}, whose tracks are of "
                f"{cameras_as_text(others)}. Bind it to a run over the tracks of "
                f"its own camera"
            )
            found.append(Problem(step_id, where, message))
    return found


def _bound_cameras(joined: JoinedCameras, step_id: str) -> set[str]:
    """The known cameras of the run that *step_id* is bound to.

    Those of the entries that the step covers. A run that holds none of them, as a fit
    over other entries, is judged by every camera that it names.
    """
    held = joined.of_served(step_id)
    covered = [held[entry] for entry in joined.targets[step_id] if entry in held]
    return set[str]().union(*(covered or held.values()))


def _fits_again(
    step: FeatureStepSpec, planned: PlannedStep, catalog: DeclarationCatalog
) -> bool:
    """Whether *step* records the inputs of its fit, which a refit needs.

    A step that reads several cameras records none, as its params say. Any other
    step is read off the built feature, as ``records_fit_inputs`` reads it, and off
    the class and the step's params (:func:`~.resolve.declared_fit`) for a step
    whose identity is unresolved, which a feature that could not be built leaves.
    """
    if views_params("feature", step.feature, step.params):
        return False
    if planned.run_id is not None:
        return planned.fits or planned.scope_dependent
    fits, scope_dependent = declared_fit(
        step.feature, step.params, catalog[step.feature]
    )
    return fits or scope_dependent


def _with_asked_refit(
    ds: Dataset,
    step: FeatureStepSpec,
    planned: PlannedStep,
    *,
    catalog: DeclarationCatalog,
    target: frozenset[Entry],
    execution_id: str,
) -> PlannedStep:
    """*planned* as a request asking it to fit again plans it.

    The step names its refit ``asked`` and is asked for its whole *target*: every
    entry is computed from the new fit. A step that fits nothing is
    left as it is, and :func:`_refit_problems` refuses it. So is a step whose run
    records a fit by *execution_id*, the attempt the request assigns it: the
    refit is made, and the step reads as the dataset holds it. A retry of that
    attempt then loads the fit, and the steps below it read it complete.
    """
    if not _fits_again(step, planned, catalog):
        return planned
    if (
        execution_id
        and planned.run_id is not None
        and fitted_by(
            feature_run_root(ds, planned.storage_name, planned.run_id), execution_id
        )
    ):
        return planned
    return replace(
        planned,
        refit=asked_refit(planned.refit),
        spec=replace(planned.spec, entries=_named(sorted(target))),
    )


def _refit_problems(
    steps: Mapping[str, Step],
    expansions: Mapping[str, tuple[str, ...]],
    planned: Mapping[str, PlannedStep],
    asked: frozenset[str],
    *,
    catalog: DeclarationCatalog,
    bind: Mapping[str, BoundRef],
    pins: Mapping[str, str],
) -> list[Problem]:
    """What is wrong with the steps a request asks to fit again, at ``refit``.

    Each must be a feature step of the recipe that fits. A name that is no step
    is a problem of the graph, its name quoted in the message, as a bind's is. A
    bound or pinned step serves its run and fits nothing. A step of *expansions*
    names each of its planned ids that is neither, and is a problem when all are.
    *steps* are as for :func:`_bind_problems`.
    """
    found: list[Problem] = []
    for step_id in sorted(asked):
        step = steps.get(step_id)
        if step is None:
            message = (
                f"refit {step_id!r} names no step of the recipe"
                + unknown_camera_hint(step_id, expansions)
            )
            found.append(Problem("", "refit", message))
            continue
        if isinstance(step, OpStepSpec):
            message = (
                f"{step.kind} is an op step, and only a feature step that fits "
                f"can be fitted again"
            )
            found.append(Problem(step_id, "refit", message))
            continue
        planned_ids = expansions.get(step_id, (step_id,))
        # The ids of one step are of one feature with the same params, so they fit alike.
        fitted = [name for name in planned_ids if name not in bind and name not in pins]
        if planned_ids and not fitted:
            if step_id in expansions:
                message = (
                    f"the request binds or pins every camera of {step_id!r} to a run, "
                    f"which the step serves without fitting. Leave {step_id!r} out of "
                    f"refit, or a camera of it out of bind and pins"
                )
            else:
                held, field_name = (
                    ("binds", "bind") if step_id in bind else ("pins", "pins")
                )
                message = (
                    f"the request {held} this step to a run, which the step serves "
                    f"without fitting. Leave it out of refit or out of {field_name}"
                )
            found.append(Problem(step_id, "refit", message))
        elif fitted and not _fits_again(step, planned[fitted[0]], catalog):
            if views_params("feature", step.feature, step.params):
                message = (
                    f"{step.feature} reads several cameras and fits no model, and "
                    f"cannot be fitted again"
                )
            # A definition that declares no fit can still have a fit method, which
            # no model keeps it from running.
            elif is_definition_slug(step.feature) and not catalog[step.feature].fits:
                message = (
                    f"{step.feature} declares neither fits = True nor "
                    f"scope_dependent = True, so it cannot be fitted again. If it "
                    f"fits, declare fits = True in the definition and define it again"
                )
            else:
                message = (
                    f"{step.feature} fits nothing here, as a step given a model "
                    f"applies it, and cannot be fitted again"
                )
            found.append(Problem(step_id, "refit", message))
    return found


def _link_unreachable_problems(
    ds: Dataset, steps: Sequence[PlannedStep]
) -> list[Problem]:
    """The steps that would compute what an unreachable link provides.

    A step is refused, at ``link_unreachable``, when the :data:`LINKED_KIND` of
    its planned artifact's kind names a kind that a link of *ds* provides and
    a fresh lookup of that kind cannot open the link. The lookup is fresh
    because one dataset plans every step of a request run in one process, and a
    link that opened for an earlier step may be offline by a later one.
    Computing the step into this dataset would duplicate what the link holds. A
    step that is complete over its target is not refused, nor is one without a
    planned artifact or whose artifact kind no link provides.
    """
    found: list[Problem] = []
    offline: dict[LinkedKind, tuple[DatasetLink, ...]] = {}
    for planned in steps:
        if planned.is_complete or planned.artifact is None:
            continue
        kind = LINKED_KIND.get(planned.artifact.kind)
        if kind is None:
            continue
        if kind not in offline:
            offline[kind] = ds.fresh_unreachable_links(kind)
        for link in offline[kind]:
            message = (
                f"its {kind} are read through link {link.id!r} "
                f"(provides {', '.join(link.provides)}), which is not reachable "
                f"at {ds.resolve_link_path(link)}. Computing the step here would "
                f"duplicate what the link holds; plan again once it is reachable"
            )
            found.append(Problem(planned.step_id, "link_unreachable", message))
    return found


def _definition_model_run_problems(
    ds: Dataset,
    step: FeatureStepSpec,
    step_plan: PlannedStep,
    *,
    bind: Mapping[str, BoundRef],
    pins: Mapping[str, str],
) -> list[Problem]:
    """What is wrong with the fit run that a definition's ``model`` names.

    A ``model`` written as literal params names its run, and a reference names
    the run of a step that *bind* or *pins* resolves. A reference to a step the
    request runs names a fit that does not exist yet, and is not checked. The
    run is read through the lookup of ``ds.lookup_order("features")``, which
    imports no definition and writes nothing.

    Returns:
        A problem at ``params.model``, with the text of the refusal a run would
        raise. When an unreachable link may hold the fit, a problem at
        ``link_unreachable`` instead.
    """
    if step.params.get(MODEL_FIELD) is None:
        return []
    reference = params_step_refs(step.params).get(MODEL_FIELD)
    if reference is not None and reference.step not in {*bind, *pins}:
        return []
    slug = step_plan.spec.feature
    if not is_definition_slug(slug) or not definition_model_field(slug):
        return []
    name, digest = parse_definition_slug(slug)
    if digest is None:
        return []
    model = DefinitionModel.model_validate(step_plan.spec.params[MODEL_FIELD])
    try:
        refuse_unusable_fit_run(
            ds, model, name=name, digest=digest, storage=step_plan.storage_name
        )
    except LinkUnreachableError as unreachable:
        return [Problem(step.id, "link_unreachable", str(unreachable))]
    except (DefinitionModelMissing, DefinitionModelRefused) as refused:
        return [Problem(step.id, f"params.{MODEL_FIELD}", str(refused))]
    return []


def _definition_reference_run_problems(
    ds: Dataset,
    step: FeatureStepSpec,
    step_plan: PlannedStep,
    *,
    bind: Mapping[str, BoundRef],
    pins: Mapping[str, str],
) -> list[Problem]:
    """What is wrong with the runs that a definition's references name.

    A reference written as literal params names its run, and a reference to a
    step names the run that *bind* or *pins* resolves. A reference to a step the
    request runs names a run that does not exist yet, and is not checked. The
    runs are read through the lookup of ``ds.lookup_order("features")``, without
    importing a definition or writing a file.

    Returns:
        A problem at ``params.<field>`` for each reference that a run would
        refuse, with the text of that refusal. When an unreachable link may
        provide the run, a problem at ``link_unreachable`` instead.
    """
    slug = step_plan.spec.feature
    if not is_definition_slug(slug):
        return []
    fields = run_reference_fields(slug) - {MODEL_FIELD}
    references = params_step_refs(step.params)
    name, _ = parse_definition_slug(slug)
    found: list[Problem] = []
    for field_name, written in step.params.items():
        if field_name not in fields or written is None:
            continue
        reference = references.get(field_name)
        if reference is not None and reference.step not in {*bind, *pins}:
            continue
        run = Result[str].model_validate(step_plan.spec.params[field_name])
        try:
            refuse_unusable_reference_run(ds, run, name=name, field=field_name)
        except LinkUnreachableError as unreachable:
            found.append(Problem(step.id, "link_unreachable", str(unreachable)))
        except DefinitionReferenceMissing as refused:
            found.append(Problem(step.id, f"params.{field_name}", str(refused)))
    return found


def _pinned_view(
    pinned_inv: DatasetInventory | None,
    ref: ArtifactRef | None,
    target: frozenset[Entry],
) -> ArtifactView | None:
    """A pinned step's view: complete over *target* when its run has finished.

    ``None`` for a step that is not pinned, or whose run has not finished, which
    :func:`~.pins.refuse_unusable_pins` refuses after the walk. The pinned run
    answers for every entry of the target, as a global output does, so a step
    below it reads no entry missing from it.
    """
    if pinned_inv is None or not isinstance(ref, FeatureRunRef):
        return None
    # Imported here, because pins imports this module.
    from .pins import pinned_run_complete

    record = pinned_inv.record(ref)
    if record is None or not pinned_run_complete(record):
        return None
    return ArtifactView(
        coverage=Coverage[Entry](target=target, present=frozenset(), covers_all=True),
        status="complete",
        drift=record.drift,
        finished=True,
        refit=record.refit,
    )


def _pinned_input_problems(recipe: Recipe, pins: Mapping[str, str]) -> list[Problem]:
    """A problem of each step that reads a pinned step through ``inputs`` or views.

    A pinned run's per-entry output covers the entries it was fit on alone, so
    a reader over other entries would find none of its own. An apply reads the
    pinned fit through its ``model`` instead.
    """
    found: list[Problem] = []
    for step in recipe.steps:
        reads: list[tuple[str, str, str]] = []
        if isinstance(step, FeatureStepSpec):
            reads = [
                (item.step, "inputs", "its inputs")
                for item in step.inputs
                if isinstance(item, StepRef)
            ]
        for field_name, ref in view_references(step).items():
            if isinstance(ref.cameras, list):
                where = f"params.{field_name}"
                reads.extend((name, where, where) for name in referenced_step_ids(ref))
        for name, where, through in reads:
            if name not in pins:
                continue
            message = (
                f"{step.id!r} reads pinned step {name!r} through {through}, and the "
                f"pinned run covers only the entries it was fit on. Read the fit "
                f"through a model reference, as an apply does, or leave {name!r} "
                f"unpinned"
            )
            found.append(Problem(step.id, where, message))
    return found


def _reach_of(step: FeatureStepSpec, resolution: _Resolution) -> Reach:
    """The temporal reach of a feature step: the built feature's, else its params'."""
    if resolution.reach is not None:
        return resolution.reach
    cls = feature_class_for_slug(step.feature)
    return UNDECLARED if cls is None else recipe_reach(cls, step.params)


def _as_recorded(base: PlannedStep, run_id: str) -> PlannedStep:
    """Replace a feature step's resolved identity with the one it actually got.

    Feature steps only, and the asymmetry is not an omission. An op step
    covers its whole scope or none of it, so no op's identity is a function of
    how much of that scope turned out to be there. A ``scope_dependent``
    feature's identity covers the entry set it was fitted over, and *that* can
    differ from what was intended whenever some of the intended entries turn
    out not to be there.
    """
    if not run_id or base.kind != "feature" or run_id == base.run_id:
        return base
    return replace(
        base,
        run_id=run_id,
        artifact=FeatureRunRef(name=base.storage_name, run_id=run_id),
    )


def _unresolved(
    step: Step,
    target: frozenset[Entry],
    recipe: Recipe,
    resolved: Mapping[str, ResolvedStep],
    *,
    tracks_run_id: str | None = None,
    pairs: Literal["once"] | None = None,
    scoped: _ScopedConversion | None = None,
    cameras_named: Mapping[Entry, frozenset[str]],
) -> PlannedStep:
    """The record for a step whose identity nothing above it can supply.

    It still carries a spec, because what to run is known even when what the run
    will be called is not -- and a caller executing the graph reads the spec,
    resolving the identity itself at the moment it has what the plan lacked.

    Its scope comes from :func:`_op_scope`. ``_plan_step`` overwrites this
    spec's entries through :func:`_entries_for`, which asks the same helper.
    One helper answers for both sites, and a scope-free op is given no scope
    on either.
    """
    spec = resolve_step_spec(
        recipe,
        step.id,
        resolved,
        entries=_op_scope(step.kind, target, scoped=scoped, cameras_named=cameras_named)
        if isinstance(step, OpStepSpec)
        else Scope(),
        tracks_run_id=tracks_run_id,
        pairs=pairs,
    )
    return PlannedStep(
        step_id=step.id,
        kind="op" if isinstance(step, OpStepSpec) else "feature",
        runs=step.kind if isinstance(step, OpStepSpec) else step.feature,
        spec=spec,
        run_id=None,
        storage_name="" if isinstance(step, OpStepSpec) else spec.storage_name,
    )


def narrow_to_step_scope(
    entries: frozenset[Entry], scope: Scope | None
) -> frozenset[Entry]:
    """The entries of *entries* that a step's *scope* selects, else all."""
    if scope is None:
        return entries
    selected = scope.selecting()
    return frozenset(entry for entry in entries if selected(entry))


def _step_target(
    step_id: str,
    target: frozenset[Entry],
    step_scopes: Mapping[str, Scope],
    held: Collection[str],
) -> frozenset[Entry]:
    """The entries of *target* that *step_id*'s scope selects, all without one.

    *held* is as for :func:`~.step_ids.step_scope_of`.
    """
    return narrow_to_step_scope(target, step_scope_of(step_scopes, step_id, held=held))


def _step_scope_problems(
    recipe: Recipe,
    steps: Mapping[str, Step],
    planned: Mapping[str, PlannedStep],
    step_scopes: Mapping[str, Scope],
    *,
    catalog: DeclarationCatalog,
    bind: Mapping[str, BoundRef],
    pins: Collection[str],
    deferred: str | None,
    scoped: Mapping[str, _ScopedConversion],
    expanded: _ExpandedSteps,
    expansions: Mapping[str, tuple[str, ...]],
    recipe_scoped: Mapping[str, str],
    removed: Collection[str],
    unresolved: Collection[str],
) -> list[Problem]:
    """The problems of a plan's scopes, at ``step_scopes.<id>`` or ``scope``.

    A refusal that the request scope alone causes is at ``scope``, and every
    other one is at ``step_scopes.<id>``.

    *steps* are as for :func:`_bind_problems`. A key naming no step, a scope on a
    step that takes none (an op of ``scope_takes = "none"``, a step a ``bind``
    resolves, or an expanded step whose every camera is bound), a scope naming
    cameras, which a request refuses, and a scope that selects no entry are
    refused. A key of pinned ids alone is dropped before this
    (:func:`~.recipe_scopes.unnarrowed_pins`). An unread step is not refused for
    selecting no entry, since it runs nothing. A step scope whose entries are all
    left out is not one of them, and its step is settled. The scope of a step of
    *expansions* is one only when it leaves no camera that it narrows an
    entry. A scope that selects no entry is not refused while a conversion of
    this graph defers the entries, and the step refuses it when it runs. A
    ``convert-tracks`` step takes a scope, which selects among the raw rows of
    its format and not among the plan's entries. The request scope and the step
    scope narrow it together (:func:`_scoped_conversion`), and it is refused,
    naming the scope that does it, when they select no raw row that names a
    sequence and no raw file that names none can be read under them
    (:func:`~mosaic.core.dataset.unnamed_file_selected`). A scope that can
    select an entry of such a file leaves the file to the run, which refuses
    the scope if the file's entries fall outside it. A step reading another's
    entries through ``inputs`` or ``tracks`` must be planned over a subset of
    that step's target, at the place it reads it, and so must a step that reads
    views, and an op below one (:func:`_entry_parents`). Any other params reference
    and ``after`` carry no entry rule: a test-scoped step may read a model fitted
    on the training entries. *recipe_scoped* is the phrase of each step whose scope
    came from the recipe, *removed* are the recipe steps whose scope an empty scope
    of the request removed, and *unresolved* are the planned ids whose recipe scope
    did not resolve, which have that problem alone. A camera's scope that shares no
    entry with the recipe's is refused at the camera's key alone.
    """
    found: list[Problem] = []
    # A bind of an expanded step's own id is refused as a bind. An apply pins that
    # id where it is a planned one.
    held = held_ids(
        (name for name in bind if name not in expansions),
        (name for name in pins if name in planned),
    )
    for step_id in sorted(scoped):
        if planned[step_id].unread and scoped[step_id].unreadable_by != "request":
            continue
        refusal = _unreadable_conversion(
            step_id, scoped[step_id], recipe_scoped.get(step_id)
        )
        if refusal is not None:
            found.append(refusal)
    for step_id in sorted(step_scopes):
        where = f"step_scopes.{step_id}"
        step = steps.get(step_id)
        if step is None:
            known = expansions.get(split_step_id(step_id)[0]) or tuple(planned)
            message = (
                f"no step {step_id!r} in this recipe. The plan has "
                f"{listed([repr(name) for name in known])}"
            )
            found.append(Problem("", where, message))
            continue
        planned_ids = expansions.get(step_id, (step_id,))
        if (
            isinstance(step, OpStepSpec)
            and catalog.entries[step.kind].scope_takes == "none"
        ):
            found.append(Problem(step_id, where, unnarrowable_message(step.kind)))
            continue
        narrowed_ids = [name for name in planned_ids if name not in held]
        if planned_ids and not narrowed_ids:
            message = (
                f"the submission binds every camera of {step_id!r} to a run, "
                f"which takes no scope"
                if step_id in expansions
                else f"the submission binds {step_id!r} to a run, which takes no scope"
            )
            found.append(Problem(step_id, where, message))
            continue
        if step_scopes[step_id].addresses_cameras:
            message = (
                "names cameras. A step scope narrows the (group, sequence) "
                "entries a step covers"
            )
            found.append(Problem(step_id, where, message))
            continue
        if isinstance(step, OpStepSpec) and _reads_raw_sources(step.kind):
            # Reported above, with every conversion step a scope narrows.
            continue
        _, camera = split_step_id(step_id)
        if step_id in expansions or step_id in expanded.ids | expanded.view_fed:
            # Over the entries before a quarantine, which can leave none of them.
            selects_none = bool(planned_ids) and not any(
                _step_target(name, expanded.intended[name], step_scopes, held)
                for name in narrowed_ids
            )
        else:
            selects_none = (
                not planned[step_id].coverage.target and not planned[step_id].emptied
            )
        runs_nothing = all(planned[name].unread for name in narrowed_ids)
        if selects_none and deferred is None and not runs_nothing:
            covered = (
                f"camera {camera!r} in what the submission covers"
                if camera
                else "what the submission covers"
            )
            others = {
                key: None
                for name in narrowed_ids
                for key in step_scope_keys(step_scopes, name)
                if key != step_id
            }
            recipe_step = split_step_id(step_id)[0]
            own_entries = any(
                narrow_to_step_scope(expanded.intended[name], step_scopes[step_id])
                for name in narrowed_ids
            )
            if recipe_step in recipe_scoped and others and own_entries:
                if step_id == recipe_step:
                    # The cameras' keys leave nothing of the recipe's scope, and
                    # each has this problem.
                    continue
                message = (
                    f"the recipe scopes {recipe_step!r} to "
                    f"{recipe_scoped[recipe_step]}, which shares no entry with your "
                    f"scope for {step_id!r}. Give {recipe_step!r} a scope as well to "
                    "replace the recipe's"
                )
            elif others and own_entries:
                keys = and_listed([repr(key) for key in (step_id, *others)])
                message = (
                    f"the step scopes of {keys} have no entry in common of {covered}. "
                    "A camera of a step takes the entries that the scope of the step "
                    "and its own both select, so name an entry in both, or leave one "
                    "scope out"
                )
            elif taken := [
                name
                for name in planned_ids
                if name in held
                and narrow_to_step_scope(expanded.intended[name], step_scopes[step_id])
            ]:
                message = (
                    f"the entries it selects are those of "
                    f"{and_listed([repr(name) for name in taken])}, which the "
                    "submission binds or pins to a run and which take no scope. Name "
                    f"an entry of {step_id!r} that no bind or pin serves, or leave "
                    "the scope out"
                )
            elif step_id in recipe_scoped:
                fits = any(planned[name].fits for name in narrowed_ids)
                message = (
                    f"the recipe scopes this step to {recipe_scoped[step_id]}, which "
                    f"selects no entry of {covered}. "
                    f"{_covering_advice(step_id, fits=fits)}"
                )
            else:
                message = (
                    f"selects no entry of {covered}. A step scope "
                    "is intersected with the request's scope, so the request must "
                    "cover every step's scope: leave its scope unset to cover the "
                    "whole dataset, and name entries or groups the dataset holds"
                )
            found.append(Problem(step_id, where, message))
    if step_scopes or expanded.ids or expanded.view_fed:
        found.extend(
            _input_coverage_problems(
                recipe,
                planned,
                step_scopes,
                held,
                expanded,
                recipe_scoped=recipe_scoped,
                removed=removed,
                unresolved=unresolved,
            )
        )
    return found


def _unreadable_conversion(
    step_id: str, scoped: _ScopedConversion, recipe_phrase: str | None
) -> Problem | None:
    """The problem of a conversion step whose scope selects nothing it can read.

    Reported at the request scope when that scope alone selects nothing, and at
    the step's scope otherwise. The message names the scope that selects nothing,
    or both when only their intersection does. *recipe_phrase* is what the recipe
    names, when the step's scope came from it.
    """
    if scoped.unreadable_by is None:
        return None
    subject, verb = {
        "request": ("the request scope", "selects"),
        "step": ("", "selects"),
        "both": ("the request scope and the step scope together", "select"),
    }[scoped.unreadable_by]
    reason = (
        "no file that names none can hold an entry of it, because each is filed "
        "under a group that the scope leaves out"
        if scoped.unnamed_rows
        else "every raw row of the format names one"
    )
    found = f"no raw row of the format that names a sequence, and {reason}"
    where = "scope" if scoped.unreadable_by == "request" else f"step_scopes.{step_id}"
    if recipe_phrase is None or scoped.unreadable_by == "request":
        message = (
            f"{subject} {verb} {found}. Name an entry, group or sequence that "
            "tracks_raw/index.csv holds"
        ).strip()
    else:
        selects = (
            "which selects"
            if scoped.unreadable_by == "step"
            else "and together with the request scope it selects"
        )
        message = (
            f"the recipe scopes this step to {recipe_phrase}, {selects} {found}. "
            # A conversion fits nothing.
            f"{_covering_advice(step_id, fits=False)}"
        )
    return Problem(step_id, where, message)


def _covering_advice(step_id: str, *, fits: bool) -> str:
    """What to do when the recipe's scope of *step_id* selects nothing.

    For a step that *fits*, an empty scope widens what it is fitted on, so the
    message says that, and names the recipe's scope first.
    """
    token = shlex.quote(f"{step_id}={{}}")
    empty = json.dumps({step_id: None})
    given = f"--step-scope {token} (step_entries: {empty})"
    if not fits:
        return f"Cover what the recipe names, or cover the whole request scope with {given}"
    return (
        f'Change the step\'s "scope" in the recipe, or give {given} to cover the '
        "whole request scope. The step then fits on every entry of it."
    )


def _input_coverage_problems(
    recipe: Recipe,
    planned: Mapping[str, PlannedStep],
    step_scopes: Mapping[str, Scope],
    held: Collection[str],
    expanded: _ExpandedSteps,
    *,
    recipe_scoped: Collection[str],
    removed: Collection[str],
    unresolved: Collection[str],
) -> list[Problem]:
    """A problem at each data input of a step planned over fewer entries than it.

    A step that reads views is asked of each camera's step for the entries that have
    the camera, those of the step before step scopes (*expanded*). A step whose views
    are refused is not checked.

    A step that stacks its inputs reads each entry from one of them, so its
    entries must lie within the **union** of what its inputs are asked for, and
    a problem is reported once at ``inputs``. They must also be asked for
    disjoint entries within the step's own, because the run refuses an entry
    two of them hold. The planner sees what each is asked for, not what a
    scope-free run already holds from an earlier request, so that case is
    still refused only when the step runs.

    A problem at a reader of a parent that has a step scope names every step
    that reads entries outside that scope, so one refusal says all that
    narrowing the parent asks of the recipe (:class:`_Narrowing`). *held* are the
    bound and pinned steps, which take no scope. The rule does not apply to one of
    them, nor to an unread step, since neither runs, nor to a step of *unresolved*.
    *recipe_scoped* are the recipe steps whose scope came from the recipe, whose
    readers are told to copy it. *removed* are those whose scope the request emptied.
    """
    findings: list[Problem | _Refusal] = []
    for step in recipe.steps:
        if step.id in held or step.id in unresolved or planned[step.id].unread:
            continue
        findings.extend(_coverage_findings(step, planned, expanded))
    refusals = [found for found in findings if isinstance(found, _Refusal)]
    narrowings: dict[str, _Narrowing] = {}
    for parent in sorted({refusal.parent for refusal in refusals}):
        narrowing = _narrowing_for(
            recipe,
            parent,
            refusals,
            planned,
            step_scopes,
            held,
            expanded,
            recipe_scoped=recipe_scoped,
            removed=removed,
            unresolved=unresolved,
        )
        if narrowing is not None:
            narrowings[parent] = narrowing
    values = _scope_values(narrowings, step_scopes, recipe_scoped, removed)
    problems: list[Problem] = []
    for found in findings:
        if isinstance(found, _Refusal):
            message = _refusal_message(found, narrowings.get(found.parent), values)
            found = Problem(found.step, found.where, message)
        problems.append(found)
    return problems


def _view_run_problems(
    ds: Dataset,
    recipe: Recipe,
    planned: Mapping[str, PlannedStep],
    *,
    targets: Mapping[str, frozenset[Entry]],
    exempt: Collection[str],
) -> list[Problem]:
    """The literal camera mappings that the run of their step refuses.

    A mapping written into the recipe names a tracks variant or a run for each
    camera itself, and nothing else compares them with the cameras that name them.
    A reference to the step of each camera is right by construction. Each step is
    judged over the entries that it computes, by the refusal of its run
    (:func:`~..manifest.view_camera_refusal`), so a complete step has none.
    """
    problems: list[Problem] = []
    for step in recipe.steps:
        found = planned[step.id]
        if (
            step.id in exempt
            or not isinstance(step, FeatureStepSpec)
            or found.is_complete
        ):
            continue
        references = params_step_refs(step.params)
        literal = views_params("feature", found.spec.feature, found.spec.params)
        for field_name, value in literal.items():
            if field_name in references:
                continue
            computed = computed_entries(found, targets[step.id])
            if not computed:
                continue
            try:
                refusal = view_camera_refusal(
                    ds,
                    CameraViews.model_validate(value),
                    Scope(entries=sorted(computed)),
                )
            except FileNotFoundError:
                # Outputs that are gone are not a camera: the run says so.
                continue
            if refusal is not None:
                problems.append(Problem(step.id, f"params.{field_name}", refusal))
    return problems


def _view_camera_findings(
    recipe: Recipe,
    planned: Mapping[str, PlannedStep],
    expanded: _ExpandedSteps,
    exempt: Collection[str],
    *,
    recipe_scoped: Collection[str],
) -> tuple[list[Problem], list[Problem], list[ViewGap]]:
    """The problems and the cautions of the entries that lack a camera of a view.

    Of each entry of a views step that the step of a camera does not hold before
    step scopes, the media index says whether the camera was filmed. A filmed camera
    that the scope leaves out is the problem of :func:`~.cameras.unread_view_problems`
    and has no finding here. A camera never filmed is one whether the scope names it
    or not. A step that depends on its scope would cover fewer
    entries than its run id names without the tracks of a filmed camera, which is a
    problem. Every other finding is a caution.

    Nothing is compared for a submitted request, whose expansion reads no cameras:
    it was compared before the submission, and a camera indexed since changes
    nothing.

    Args:
        recipe: The planned steps.
        planned: What the plan made of each.
        expanded: The expansion, with the entries of each step before step scopes.
        exempt: The steps that are not executed, or whose recipe scope did not
            resolve.
        recipe_scoped: The steps whose step scope came from the recipe.

    Returns:
        The problems, then the cautions, then each entry that either names.
    """
    problems: list[Problem] = []
    cautions: list[Problem] = []
    gaps: list[ViewGap] = []
    effect = (
        "The run fails these entries view_missing, and a step below that depends on "
        "its scope is then refused coverage_shortfall"
    )
    if not expanded.entry_cameras:
        return problems, cautions, gaps
    for step in recipe.steps:
        if step.id in exempt or step.id in expanded.expansion.refused_views:
            continue
        found = planned[step.id]
        for field_name, ref in view_references(step).items():
            if not isinstance(ref.cameras, list):
                continue
            unfilmed: dict[Entry, list[str]] = {}
            untracked: dict[Entry, list[str]] = {}
            for camera, viewed in zip(
                ref.cameras, referenced_step_ids(ref), strict=True
            ):
                for entry in found.coverage.target - expanded.left[viewed]:
                    filmed = camera in expanded.entry_cameras.get(entry, ())
                    named = expanded.cameras_named.get(entry, (camera,))
                    if filmed and camera not in named:
                        continue
                    lacking = untracked if filmed else unfilmed
                    lacking.setdefault(entry, []).append(camera)
            where = f"params.{field_name}"
            advice = leaving_entries_out(step.id, f"step {step.id!r}", recipe_scoped)
            remedies = f"{advice[0].upper()}{advice[1:]}, or pass allow_partial"
            absent = {
                entry: f"{cameras_as_text(cameras)} of {entry_token(*entry)}"
                for entry, cameras in sorted(unfilmed.items())
            }
            without = {
                entry: f"{entry_token(*entry)} has no tracks of "
                f"{cameras_as_text(cameras)}"
                for entry, cameras in sorted(untracked.items())
            }
            gaps.extend(
                ViewGap(step.id, entry, f"the media index lists no {text}")
                for entry, text in absent.items()
            )
            gaps.extend(
                ViewGap(step.id, entry, text) for entry, text in without.items()
            )
            if unfilmed:
                shown = listed(list(absent.values()), MISSING_SAMPLE)
                message = (
                    f"the media index lists no {shown}, which step {step.id!r} "
                    f"reads. {effect}. {remedies}"
                )
                cautions.append(Problem(step.id, where, message))
            if not untracked:
                continue
            shown = listed(list(without.values()), MISSING_SAMPLE)
            unread = f"{shown}, which step {step.id!r} reads."
            if found.kind == "feature" and found.scope_dependent:
                message = (
                    f"{unread} The step depends on its scope, and would cover fewer "
                    f"entries than its run id names. Track the camera, or {advice}"
                )
                problems.append(Problem(step.id, where, message))
            else:
                message = (
                    f"{unread} {effect}. {remedies}. Tracking the camera also works"
                )
                cautions.append(Problem(step.id, where, message))
    return problems, cautions, gaps


@dataclass(frozen=True)
class _Refusal:
    """A reader of *parent* planned over entries *parent* is not asked for.

    Attributes:
        step: The reader.
        parent: The step it reads entry by entry (:func:`_entry_parents`).
        where: Where it reads it.
        outside: The entries of the reader outside the parent, sorted.
    """

    step: str
    parent: str
    where: str
    outside: tuple[Entry, ...]


@dataclass(frozen=True)
class _Narrowing:
    """What narrowing one parent asks of the readers below it.

    Attributes:
        scope: The parent's step scope.
        readers: The steps to narrow to it, in topological order.
        carrier: The reader whose message holds the values to paste, the first
            refused one in topological order.
        dependent: The ``readers`` whose identity covers their entries.
        recipe_keys: The keys of the step scopes that narrow the parent, when the
            recipe's scope is one of them: that key alone, or it and a camera's.
            Empty when the recipe does not narrow the parent.
        recipe_advice: What to change so that the readers read within the parent,
            when the recipe's scope alone narrows it. ``None`` otherwise.
        copies_scope: Whether ``recipe_advice`` is to copy the parent's scope to
            each reader.
        own_scopes: Whether a reader has a step scope of its own, from the recipe
            or the request.
        apart: The readers with a step scope of their own that share no entry
            with the parent.
    """

    scope: Scope
    readers: tuple[str, ...]
    carrier: str
    dependent: tuple[str, ...]
    recipe_keys: tuple[str, ...]
    recipe_advice: str | None
    copies_scope: bool
    own_scopes: bool
    apart: tuple[str, ...]


def _coverage_findings(
    step: Step,
    planned: Mapping[str, PlannedStep],
    expanded: _ExpandedSteps,
) -> list[Problem | _Refusal]:
    """The stacking problems of *step*, then each read of a narrower parent.

    A camera's step that a views reference names, and the step that an op below a
    views op reads, are left to :func:`_emptied_parent_problems` once all their
    entries are left out.
    """
    if step.id in expanded.expansion.refused_views:
        return []
    target = planned[step.id].coverage.target
    reads = _entry_parents(step, expanded.view_fed)
    found: list[Problem | _Refusal] = []
    stacked = planned[step.id].stacked_parents
    if stacked:
        covered = frozenset(
            entry
            for parent in stacked
            if parent in planned
            for entry in planned[parent].coverage.target
        )
        outside = sorted(target - covered)
        if outside:
            sample = ", ".join(str(entry) for entry in outside[:MISSING_SAMPLE])
            named = " and ".join(repr(parent) for parent in stacked)
            message = (
                f"{len(outside)} entries of {step.id!r} are outside what any of "
                f"{named} is asked for: {sample}. Narrow {step.id!r} to entries "
                "its inputs cover, or widen one of them"
            )
            found.append(Problem(step.id, "inputs", message))
        held: dict[Entry, list[str]] = {}
        for parent in stacked:
            if parent in planned:
                for entry in planned[parent].coverage.target & target:
                    held.setdefault(entry, []).append(parent)
        twice = sorted(entry for entry, parents in held.items() if len(parents) > 1)
        if twice:
            sample = ", ".join(str(entry) for entry in twice[:MISSING_SAMPLE])
            named = " and ".join(repr(parent) for parent in stacked)
            message = (
                f"{len(twice)} entries of {step.id!r} are asked of more than one "
                f"of {named}: {sample}. Inputs that stack must hold disjoint "
                "entries, because scoring an entry twice would count it twice. "
                f"Narrow {step.id!r} or give each input its own entries"
            )
            found.append(Problem(step.id, "inputs", message))
        reads = [read for read in reads if read.parent not in stacked]
    for read in reads:
        above = planned.get(read.parent)
        if above is None or (read.through != "edge" and above.emptied):
            continue
        asked = target
        if read.through == "views":
            asked = target & expanded.left[read.parent]
        outside = sorted(asked - above.coverage.target)
        if outside:
            found.append(_Refusal(step.id, read.parent, read.where, tuple(outside)))
    return found


def _narrowing_for(
    recipe: Recipe,
    parent: str,
    refusals: Sequence[_Refusal],
    planned: Mapping[str, PlannedStep],
    step_scopes: Mapping[str, Scope],
    held: Collection[str],
    expanded: _ExpandedSteps,
    *,
    recipe_scoped: Collection[str],
    removed: Collection[str],
    unresolved: Collection[str],
) -> _Narrowing | None:
    """What to narrow so that no reader of *parent* is asked for more than it.

    The walk starts at each refused reader of *parent* and goes down through
    the reads of :func:`_entry_parents` alone: any other params reference and
    ``after`` carry no entry rule, which is also why ``topo.descendants_of`` is not
    used. A step is listed when its target is not within the parent's, and the walk
    goes on only below a listed step, because a step within the parent's target
    keeps what reads it within the parent's too. A step that reads a listed step as
    a view is measured over the entries that have the camera. A step of *held* takes
    no scope, an unread step or one of *unresolved* is not refused and a step that
    stacks its inputs holds the union of them, so the walk does not enter any of
    them.

    Returns:
        The narrowing, or ``None`` when *parent* has no step scope.
    """
    scope = step_scope_of(step_scopes, parent, held=held)
    if scope is None:
        return None
    within = planned[parent].coverage.target
    children: dict[str, list[tuple[str, bool]]] = {}
    for step in recipe.steps:
        if step.id in expanded.expansion.refused_views:
            continue
        if planned[step.id].stacked_parents:
            continue
        for read in _entry_parents(step, expanded.view_fed):
            children.setdefault(read.parent, []).append(
                (step.id, read.through == "views")
            )
    refused = [refusal for refusal in refusals if refusal.parent == parent]
    listed: set[str] = set()
    # Each step to measure, with the entries that it is measured over, all for None.
    pending: list[tuple[str, frozenset[Entry] | None]] = [
        (refusal.step, None) for refusal in refused
    ]
    while pending:
        step_id, over = pending.pop()
        if step_id in listed or step_id in held or step_id in unresolved:
            continue
        if planned[step_id].unread:
            continue
        asked = planned[step_id].coverage.target
        if over is not None:
            asked &= over
        if asked <= within:
            continue
        listed.add(step_id)
        pending.extend(
            (child, expanded.left[step_id] if as_view else None)
            for child, as_view in children.get(step_id, ())
        )
    order = {step.id: index for index, step in enumerate(topological_order(recipe))}
    readers = tuple(sorted(listed, key=order.__getitem__))
    carrier = min((refusal.step for refusal in refused), key=order.__getitem__)
    keys = step_scope_keys(step_scopes, parent, held=held)
    recipe_step = split_step_id(parent)[0]
    recipe_keys = keys if recipe_step in recipe_scoped else ()
    written = recipe.step(parent).scope if recipe_keys == (recipe_step,) else None
    advice, copies = (
        (None, False)
        if written is None
        else _recipe_advice(
            recipe,
            parent,
            written,
            readers,
            step_scopes,
            held,
            recipe_scoped=recipe_scoped,
            removed=removed,
        )
    )
    return _Narrowing(
        scope=scope,
        readers=readers,
        carrier=carrier,
        dependent=tuple(
            step_id for step_id in readers if planned[step_id].scope_dependent
        ),
        recipe_keys=recipe_keys,
        recipe_advice=advice,
        copies_scope=copies,
        own_scopes=any(
            step_scope_keys(step_scopes, reader, held=held) for reader in readers
        ),
        apart=tuple(
            reader
            for reader in readers
            if within
            and step_scope_keys(step_scopes, reader, held=held)
            and within.isdisjoint(planned[reader].coverage.target)
        ),
    )


def _recipe_advice(
    recipe: Recipe,
    parent: str,
    parent_scope: RecipeScope,
    readers: Sequence[str],
    step_scopes: Mapping[str, Scope],
    held: Collection[str],
    *,
    recipe_scoped: Collection[str],
    removed: Collection[str],
) -> tuple[str, bool]:
    """What brings *readers* within *parent*, which *parent_scope* alone narrows.

    A reader with no scope of its own takes a copy of *parent_scope* in the recipe.
    A copy would replace a reader's own recipe scope, and would not apply to a
    reader that the request gives a step scope, an empty one of *removed* included,
    so each of those is told otherwise.

    Returns:
        The sentences, and whether every reader takes the copy.
    """
    copy = _recipe_scope_json(parent_scope)
    plain: dict[str, None] = {}
    own: dict[str, RecipeScope] = {}
    requested: list[str] = []
    for reader in readers:
        step_id = split_step_id(reader)[0]
        keys = step_scope_keys(step_scopes, reader, held=held)
        if step_id in removed or any(key not in recipe_scoped for key in keys):
            requested.append(reader)
            continue
        written = recipe.step(reader).scope if keys else None
        if written is None:
            plain[step_id] = None
        else:
            own[step_id] = written
    if not own and not requested:
        sentence = (
            f'To narrow them all, add "scope": {copy} to each of those steps in '
            "the recipe."
        )
        return sentence, True
    sentences: list[str] = []
    if plain:
        named = and_listed([repr(name) for name in plain])
        sentences.append(f'Add "scope": {copy} to {named} in the recipe.')
    for step_id, written in own.items():
        both = _as_one_scope(parent_scope, written)
        sentences.append(
            f'Narrow the "scope" of {step_id!r} in the recipe, so that it selects '
            f"within both its own and {copy}."
            if both is None
            else f'Set "scope": {_recipe_scope_json(both)} on {step_id!r} in the '
            "recipe."
        )
    sentences.extend(
        f"Narrow the step scope that the request gives {reader!r} to entries that "
        f"{parent!r} is asked for."
        for reader in requested
    )
    return " ".join(sentences), False


def _recipe_scope_json(scope: RecipeScope) -> str:
    """*scope* as a recipe writes it."""
    return json.dumps(scope.model_dump(mode="json"), sort_keys=True)


def _as_one_scope(first: RecipeScope, second: RecipeScope) -> RecipeScope | None:
    """The one scope that selects what both select, when a recipe can write it.

    The two keys of a scope join as AND, so a scope of roles alone and one of tags
    alone are one scope of both. Any other pair is ``None``.
    """
    by_role = [found for found in (first, second) if found.sequence_tags is None]
    by_tags = [found for found in (first, second) if found.roles is None]
    if len(by_role) != 1 or len(by_tags) != 1:
        return None
    return RecipeScope(roles=by_role[0].roles, sequence_tags=by_tags[0].sequence_tags)


def _selector_json(scope: Scope) -> str:
    """*scope* as the compact JSON selector the MCP and the CLI parse."""
    return json.dumps(
        scope.model_dump(mode="json", exclude_none=True),
        sort_keys=True,
        separators=(",", ":"),
    )


def _intersection(current: Scope | None, narrowing: Scope) -> Scope | None:
    """The selector of what *current* and *narrowing* both select, if one writes it.

    Groups and sequences are intersected field by field, ``None`` standing for
    all of them, so the result selects the cross product of the two
    intersections. A scope naming entries, or an intersection that selects
    nothing, has no selector, and the result is ``None``.
    """
    if narrowing.entries is not None or (current and current.entries is not None):
        return None
    if current is None:
        return narrowing
    groups = names_in_both(current.groups, narrowing.groups)
    sequences = names_in_both(current.sequences, narrowing.sequences)
    if groups == [] or sequences == [] or (groups is None and sequences is None):
        return None
    return Scope(groups=groups, sequences=sequences)


def _scope_values(
    narrowings: Mapping[str, _Narrowing],
    step_scopes: Mapping[str, Scope],
    recipe_scoped: Collection[str],
    removed: Collection[str],
) -> tuple[str, str] | None:
    """The ``step_entries`` value and the ``--step-scope`` tokens that narrow every reader.

    Both are one mapping, the same for every refusal: the step scopes the
    request has, with each reader to narrow given what it already selects
    intersected with the scope of each narrowed parent it reads below. The
    readers then fit over fewer entries and read within every parent. They are
    left out when a scope involved names entries or an intersection selects
    nothing, and when the two take more than :data:`MAX_SCOPE_SUGGESTION_CHARS`.

    A parent that the recipe narrows asks nothing here, because its readers are told
    of the recipe's scope. A scope that the recipe gave a step of *recipe_scoped* is
    left out unless a narrowing changes it, since a value sent for the step would
    replace it. A step of *removed* keeps its empty scope, without which the recipe's
    would return.
    """
    merged: dict[str, Scope] = dict(step_scopes)
    merged.update((step_id, Scope()) for step_id in removed)
    changed: set[str] = set()
    for parent in sorted(narrowings):
        narrowing = narrowings[parent]
        if narrowing.recipe_keys:
            continue
        for reader in narrowing.readers:
            changed.add(reader)
            narrowed = _intersection(step_scope_of(merged, reader), narrowing.scope)
            if narrowed is None:
                return None
            merged[reader] = narrowed
    merged = {
        key: scope
        for key, scope in merged.items()
        if key in changed or key not in recipe_scoped
    }
    value = json.dumps(
        {
            step_id: narrowed.model_dump(mode="json", exclude_none=True)
            for step_id, narrowed in merged.items()
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    tokens = " ".join(
        "--step-scope " + shlex.quote(f"{step_id}={_selector_json(narrowed)}")
        for step_id, narrowed in sorted(merged.items())
    )
    if len(value) + len(tokens) > MAX_SCOPE_SUGGESTION_CHARS:
        return None
    return value, tokens


def _scope_summary(scope: Scope, *, spaced: bool = False) -> str:
    """A step scope as its selector, or its size when the selector is long.

    The selector is compact, as a command takes it, unless *spaced*.
    """
    if scope.entries is not None:
        return f"{len(scope.entries)} named entries"
    text = (
        json.dumps(scope.model_dump(mode="json", exclude_none=True))
        if spaced
        else _selector_json(scope)
    )
    if len(text) <= MAX_SCOPE_SUGGESTION_CHARS // 10:
        return text
    return (
        f"{len(scope.groups or ())} groups and {len(scope.sequences or ())} sequences"
    )


def _refusal_head(refusal: _Refusal) -> tuple[str, str]:
    """What *refusal*'s reader is asked for outside its parent, and a sample of it."""
    head = (
        f"{len(refusal.outside)} entries of {refusal.step!r} are outside what "
        f"{refusal.parent!r} is asked for"
    )
    return head, ", ".join(str(entry) for entry in refusal.outside[:MISSING_SAMPLE])


def _refusal_message(
    refusal: _Refusal,
    narrowing: _Narrowing | None,
    values: tuple[str, str] | None,
) -> str:
    """Why *refusal*'s reader is asked for more than its parent, and the way out.

    *values* are the ``step_entries`` value and the ``--step-scope`` tokens, or
    ``None`` to leave them out.
    """
    step, parent = refusal.step, refusal.parent
    head, sample = _refusal_head(refusal)
    if narrowing is None:
        return (
            f"{head}: {sample}. Narrow {step!r} to entries of {parent!r}, or widen "
            f"{parent!r}"
        )
    # A recipe scope says what the parent may learn from, so no advice widens it.
    widen = "" if narrowing.recipe_keys else f", or widen {parent!r}"
    parts = [
        f"{head} (its step scope is {_scope_summary(narrowing.scope)}): {sample}.",
        f"Narrow each step that reads entries outside {parent!r}: "
        f"{and_listed([repr(name) for name in narrowing.readers])}{widen}.",
    ]
    if narrowing.dependent:
        subject = (
            f"{narrowing.dependent[0]!r} is"
            if len(narrowing.dependent) == 1
            else f"{and_listed([repr(name) for name in narrowing.dependent])} are"
        )
        parts.append(
            f"{subject} scope-dependent: narrowing one fits it over fewer entries "
            "and gives it a new run id."
        )
    if step != narrowing.carrier:
        what = "values to send"
        if narrowing.apart:
            what = "changes to make"
        elif narrowing.recipe_advice is not None:
            what = "scope to copy" if narrowing.copies_scope else "changes to make"
        parts.append(f"For the {what}, see {narrowing.carrier!r}.")
    elif narrowing.apart:
        named = and_listed([repr(name) for name in narrowing.apart])
        scopes, share = (
            ("scope", "shares") if len(narrowing.apart) == 1 else ("scopes", "share")
        )
        parts.append(
            f"The {scopes} of {named} {share} no entry with that of {parent!r}, so "
            f"narrowing leaves nothing. Change the {scopes} of {named} or of "
            f"{parent!r}."
        )
    elif narrowing.recipe_advice is not None:
        parts.append(narrowing.recipe_advice)
    elif narrowing.recipe_keys or values is None:
        # The parent's scope in place of a reader's own would widen the reader.
        parts.append(
            f"Narrow each to entries within both its own scope and that of {parent!r}."
            if narrowing.own_scopes
            else f"Narrow each to the same scope as {parent!r}."
        )
    else:
        value, tokens = values
        parts.append(
            f"To narrow them all, send step_entries={value} to plan_recipe and "
            f"submit_pipeline, or pass {tokens} to mosaic pipeline plan, submit "
            "and run."
        )
    return " ".join(parts)


def _deferring_converter(
    ds: Dataset,
    recipe: Recipe,
    narrowing: Scope | None,
    unscoped_writers: frozenset[str],
) -> str | None:
    """The step that converts this graph's tracks before any exist, or ``None``.

    Set only when the submission names no entries, the dataset holds no tracks
    and the graph converts raw files into some. The entries the graph covers
    are then the ones that conversion writes, which nothing can enumerate
    before it runs.
    """
    if narrowing is not None and narrowing.entry_pairs is not None:
        return None
    converters = [
        step.id
        for step in topological_order(recipe)
        if isinstance(step, OpStepSpec) and step.kind in unscoped_writers
    ]
    if not converters or reportable_universe(ds, None):
        return None
    return converters[0]


def _scanned_tracks_files(ds: Dataset) -> int:
    """The raw tracks files that the scan indexed, 0 when it indexed none."""
    if not ds.has_root("tracks_raw"):
        return 0
    return len(read_tracks_raw_index(ds.get_root("tracks_raw") / "index.csv"))


def _awaiting_entries(deferred_by: str) -> IdentityUnresolved:
    """Why a step's identity waits on the conversion *deferred_by*."""
    return IdentityUnresolved(
        step=deferred_by,
        because=(
            "the dataset holds no tracks yet, and the entries this step covers "
            f"are the ones step {deferred_by!r} converts"
        ),
    )


def _inherited_deferral(
    step: Step, planned: Mapping[str, PlannedStep]
) -> IdentityUnresolved | None:
    """Whether an unresolved identity above this step reaches its own.

    Only the references that *enter* an identity cascade -- inputs, the tracks
    variant, a params reference. An ``after`` edge carries no term in any payload,
    which is exactly why it exists and exactly why an unresolved identity above
    one leaves this step's own knowable.
    """
    for parent in data_parents(step):
        above = planned.get(parent)
        if above is not None and above.run_id is None:
            because = (
                above.reason.because
                if isinstance(above.reason, IdentityUnresolved)
                else f"{parent!r} could not be resolved"
            )
            return IdentityUnresolved(step=parent, because=because)
    return None


@dataclass(frozen=True, slots=True)
class _EntryRead:
    """A step that another reads entry by entry, and where.

    Attributes:
        parent: The step read.
        where: The place of the reference.
        through: A feature's ``inputs`` or ``tracks`` edge, a camera of a views
            reference, or the params field by which an op below a views op names the
            tracks variant that it reads.
    """

    parent: str
    where: str
    through: Literal["edge", "views", "source"]


def _entry_parents(step: Step, view_fed: Collection[str]) -> list[_EntryRead]:
    """The steps that *step* reads through ``inputs``, ``tracks`` and views.

    Each camera of a views reference is its planned step. An op of *view_fed*, the
    steps that take their entries from views, also reads the step of *view_fed* that
    names the tracks variant it reads. Any other params reference names no entry, and
    neither does an ``after``.
    """
    reads: list[_EntryRead] = []
    if isinstance(step, FeatureStepSpec):
        reads = [
            _EntryRead(item.step, f"inputs[{index}]", "edge")
            for index, item in enumerate(step.inputs)
            if isinstance(item, StepRef)
        ]
        if step.tracks is not None:
            reads.append(_EntryRead(step.tracks.step, "tracks", "edge"))
    elif step.id in view_fed:
        field_name = tracks_reference_field(step.kind)
        reads = [
            _EntryRead(name, f"params.{field_name}", "source")
            for name in read_by_entry(step)
            if name in view_fed
        ]
    for field_name, ref in view_references(step).items():
        if isinstance(ref.cameras, list):
            reads.extend(
                _EntryRead(name, f"params.{field_name}", "views")
                for name in referenced_step_ids(ref)
            )
    return reads


def _status_parents(
    step: Step, parents: tuple[str, ...], view_fed: Collection[str]
) -> tuple[str, ...]:
    """The *parents* this step does not read entry by entry (:func:`_entry_parents`)."""
    reads = {read.parent for read in _entry_parents(step, view_fed)}
    return tuple(parent for parent in parents if parent not in reads)


def _stacked_parents(step: Step, declared: Declaration) -> tuple[str, ...]:
    """The steps a stacking *step* reads through ``inputs``, when it reads several."""
    if not isinstance(step, FeatureStepSpec) or not declared.consumes.stacks_inputs:
        return ()
    found = tuple(
        dict.fromkeys(item.step for item in step.inputs if isinstance(item, StepRef))
    )
    return found if len(found) > 1 else ()


def _models_to_fit(
    step: FeatureStepSpec, *, bind: Collection[str], pins: Collection[str]
) -> frozenset[str]:
    """The params fields of *step* that name a step neither bound nor pinned.

    Such a reference names the run of a fit that the request has yet to run, or
    has run already, so whether that run holds a model is not asked of the plan.
    Validation refuses a step that applies.
    """
    return frozenset(
        field
        for field, reference in params_step_refs(step.params).items()
        if reference.step not in bind and reference.step not in pins
    )


def _resolve_feature_step(
    ds: Dataset,
    recipe: Recipe,
    step: FeatureStepSpec,
    *,
    target: frozenset[Entry],
    resolved: Mapping[str, ResolvedStep],
    reads: PlanReads,
    tracks_run_id: str | None = None,
    labels_run_ids: Mapping[str, str],
    pinned: bool = False,
    unchecked_models: Collection[str] = (),
    unread: bool = False,
    pairs: Literal["once"] | None = None,
    tags: _TagSource,
    scorings: _ScoringSource,
    levels: _InputLevels,
    variants: _PlannedVariants,
) -> _Resolution:
    """One feature step's identity, from its params plus what is above it.

    A problem that :func:`_feature_problems` finds leaves the identity
    unresolved, and :func:`plan_pipeline` reports it. *tracks_run_id* is the
    request's variant, which a step reading the tracks without a ``tracks``
    reference reads. An entry of two variants raises no problem of a *pinned* step,
    which takes its identity from its pin, or of an *unread* one, which does not run.
    It leaves both unnamed here.
    *unchecked_models* are the params fields that name the fit of a step this
    request runs (:func:`_models_to_fit`).
    *labels_run_ids* names the variant of a label kind that the step reads when
    no labels reference gives it one. A step reading two kinds beside such a
    name is a problem at ``labels``, since one run reads one labels variant. An
    entry of two labeled variants with none named leaves the identity
    unresolved, a problem at ``labels``, and is carried in the resolution, unless
    the step is *pinned*.
    A step that reads the tag table reads the revision of *tags*. A feature that
    reads it and does not declare the ``tags`` root is a problem at ``feature``,
    found before the table is read, as a run raises it. What that table refuses
    in the step is a problem at the params path it names, and a table with no
    revision leaves the identity unresolved.
    A labels source with ``revisions`` reads the revisions of *scorings*. What
    the source refuses in the step is a problem at ``params.<field>`` of the labels
    field, as is a source over an input whose rows carry no individual (*levels*).
    A revision that is not indexed, or tracks variants not known yet, leaves the
    identity unresolved. A revision that changed after it was indexed raises.
    *reads* holds the index reads that every step of the plan shares.
    """
    spec = resolve_step_spec(
        recipe, step.id, resolved, tracks_run_id=tracks_run_id, pairs=pairs
    )
    shared = _shared_run_problems(recipe, step, resolved)
    if shared:
        # Before the feature is built, because its inputs model refuses a run
        # listed twice.
        return _Resolution(step=_unresolved_feature(step, spec, shared[0].message))
    feature = build_step_feature(spec)
    # Pin every unpinned reference before hashing, exactly as execution does. A
    # params reference the recipe wrote literally -- a global fitter's templates,
    # named but not pinned -- is resolved from the dataset here, and a run that
    # hashed it as None would predict one identifier and execute another.
    # A run refuses a model reference that leads to no model before pinning it,
    # and the pinning below would refuse it here.
    unusable = find_unusable_model(ds, feature, unchecked=unchecked_models)
    if unusable is None:
        _ = resolve_references(ds, feature, unchecked_models=unchecked_models)
    scope_dependent = bool(getattr(feature, "scope_dependent", False))
    # Read off the instance as ``scope_dependent`` is: several features narrow
    # both in ``__init__``, as a model they are given is applied and not fitted.
    fits = bool(getattr(feature, "fits", False))
    reach = feature_reach(feature)
    if unusable is not None:
        if pinned:
            return _pinned_without_identity(step, spec, scope_dependent, fits, reach)
        where = f"params.{unusable.field}"
        problem = Problem(step.id, where, str(unusable.refusal))
        return _Resolution(
            step=_unresolved_feature(step, spec, problem.message),
            scope_dependent=scope_dependent,
            fits=fits,
            reach=reach,
            problems=(problem,),
        )

    named = _request_labels_variant(ds, spec, feature, labels_run_ids)
    if isinstance(named, str):
        return _Resolution(
            step=_unresolved_feature(step, spec, named),
            scope_dependent=scope_dependent,
            fits=fits,
            reach=reach,
            problems=(Problem(step.id, "labels", named),),
        )
    spec = named

    tag_revision: LabelRevisionRef | None = None
    tag_payload: bytes | None = None
    if isinstance(feature, ReadsTags):
        undeclared = tag_root_problem(feature)
        if undeclared is not None:
            return _Resolution(
                step=_unresolved_feature(step, spec, undeclared),
                scope_dependent=scope_dependent,
                fits=fits,
                reach=reach,
                problems=(Problem(step.id, "feature", undeclared),),
            )
        try:
            table = tags.table(feature.name)
        except IdentityDeferred as exc:
            return _Resolution(
                step=_unresolved_feature(step, spec, exc.because),
                scope_dependent=scope_dependent,
                fits=fits,
                reach=reach,
            )
        except KeyError as exc:
            problem = Problem(
                step.id,
                "tag_revision",
                f"{exc.args[0]} in tag_revision",
            )
            return _Resolution(
                step=_unresolved_feature(step, spec, problem.message),
                scope_dependent=scope_dependent,
                fits=fits,
                reach=reach,
                problems=(problem,),
            )
        found = tuple(
            Problem(step.id, where, message)
            for where, message in tag_read_problems(table.table, feature.tag_read())
        )
        if found:
            return _Resolution(
                step=_unresolved_feature(step, spec, found[0].message),
                scope_dependent=scope_dependent,
                fits=fits,
                reach=reach,
                problems=found,
            )
        tag_revision, tag_payload = tags.pin()

    unreadable = _unidentified_input_problems(step, feature, levels)
    if not unreadable and not (pinned or unread):
        unreadable = _several_variants_problems(step, spec, feature, variants)
    if unreadable:
        return _Resolution(
            step=_unresolved_feature(step, spec, unreadable[0].message),
            scope_dependent=scope_dependent,
            fits=fits,
            reach=reach,
            problems=unreadable,
        )

    labels_read: dict[str, ResolvedLabelsSource] = {}
    try:
        run_id, identified = resolve_feature_identity(
            ds,
            feature,
            scope=Scope(entries=sorted(target)),
            # The upstream's **minted** variant where the step names a producer,
            # rather than whatever the index holds. That is what lets an
            # op-to-feature edge resolve before the op has run: the variant
            # payload is params-only, so the identifier is knowable now, and
            # reading it back off an index with no rows in it yet would hash an
            # empty term where execution hashes a real one.
            tracks_run_id=spec.tracks_run_id,
            # The minted labels variant where a labels reference names a
            # conversion step, for the reason the tracks variant is minted.
            labels_run_id=spec.labels_run_id,
            frame_start=spec.filter_start_frame,
            frame_end=spec.filter_end_frame,
            overlap_frames=spec.overlap_frames,
            time_window=TimeWindow(spec.filter_start_time, spec.filter_end_time),
            join=spec.join,
            tag_revision=tag_revision,
            tag_payload=tag_payload,
            scoring_revisions=scorings.revisions,
            scoring_payloads=scorings.payloads,
            reads=reads,
            labels_read=labels_read,
        )
    except RevisionsSourceRefused as refused:
        problem = Problem(step.id, f"params.{refused.field}", str(refused))
        return _Resolution(
            step=_unresolved_feature(step, spec, problem.message),
            scope_dependent=scope_dependent,
            fits=fits,
            reach=reach,
            problems=(problem,),
        )
    except IdentityDeferred as deferred:
        return _Resolution(
            step=_unresolved_feature(step, spec, deferred.because),
            scope_dependent=scope_dependent,
            fits=fits,
            reach=reach,
        )
    except AmbiguousLabelsVariant as ambiguous_labels:
        if pinned:
            return _pinned_without_identity(step, spec, scope_dependent, fits, reach)
        # Imported here, because step_preflight imports this module.
        from .step_preflight import labels_variant_refusal

        message = str(labels_variant_refusal(step.id, ambiguous_labels))
        return _Resolution(
            step=_unresolved_feature(step, spec, message),
            scope_dependent=scope_dependent,
            fits=fits,
            reach=reach,
            problems=(Problem(step.id, "labels", message),),
            ambiguous_labels=ambiguous_labels,
        )
    except AmbiguousTracksVariant as ambiguous:
        if pinned:
            return _pinned_without_identity(step, spec, scope_dependent, fits, reach)
        problem = _ambiguous_tracks_problem(
            step.id, "tracks", ambiguous, _NAME_THE_TRACKS_STEP
        )
        return _Resolution(
            step=_unresolved_feature(step, spec, problem.message),
            scope_dependent=scope_dependent,
            fits=fits,
            reach=reach,
            problems=() if unread else (problem,),
        )
    scorings.record(scoring_revisions_read(feature, identified.label_revisions))
    return _Resolution(
        step=PlannedStep(
            step_id=step.id,
            kind="feature",
            runs=step.feature,
            spec=spec,
            run_id=run_id,
            storage_name=spec.storage_name,
            artifact=FeatureRunRef(name=spec.storage_name, run_id=run_id),
            parallelizable=feature_parallelizable(spec.feature),
        ),
        scope_dependent=scope_dependent,
        fits=fits,
        reach=reach,
        labels_sources=labels_read,
    )


def _unidentified_input_problems(
    step: FeatureStepSpec, feature: Feature, levels: _InputLevels
) -> tuple[Problem, ...]:
    """A problem at each revisions source of a step whose rows carry no individual.

    A revision labels the individuals of its events, so the rows a step reads must
    name one. The rows of the step's first input are those of an output of
    ``emits`` level ``unidentified``, which resolves to the entity level ``global``.
    """
    if not step.inputs or not isinstance(step.inputs[0], StepRef):
        return ()
    above = step.inputs[0].step
    if levels.of(above) != "global":
        return ()
    return tuple(
        Problem(
            step.id,
            f"params.{field_name}",
            f"{feature.name}: params.{field_name} reads scoring revisions, which "
            f"label individuals, and its input {above!r} writes rows of no "
            f"individual (its output is unidentified)",
        )
        for field_name, source in labels_sources(feature)
        if reads_revisions(source)
    )


def _several_variants_problems(
    step: FeatureStepSpec,
    spec: StepSpec,
    feature: Feature,
    variants: _PlannedVariants,
) -> tuple[Problem, ...]:
    """A problem at each revisions source of a step over rows of two tracks variants.

    A run refuses it (:func:`~..labels_source.several_variants_refusal`), and only
    reads the variants of runs that exist. The plan names them from the steps above,
    so the step is refused before any of those runs.
    """
    fields = [
        field_name
        for field_name, source in labels_sources(feature)
        if reads_revisions(source)
    ]
    if not fields:
        return ()
    read = variants.read_by(step, spec)
    if len(read) < 2:
        return ()
    return tuple(
        Problem(
            step.id,
            f"params.{field_name}",
            several_variants_refusal(f"{feature.name}: params.{field_name}", read),
        )
        for field_name in fields
    )


def _request_labels_variant(
    ds: Dataset, spec: StepSpec, feature: Feature, labels_run_ids: Mapping[str, str]
) -> StepSpec | str:
    """*spec* with the variant that the request names for its labels, or why not.

    A spec whose labels reference already names the variant its conversion mints
    keeps it, as does a step that reads no kind the request names. A step that
    reads more than one kind beside a name is refused with the returned message,
    because the run it makes reads one labels variant. So is a name that no row
    of the kind's index holds, because the request has no conversion step that
    would mint it later.
    """
    if spec.labels_run_id is not None or not labels_run_ids:
        return spec
    kinds = set(labels_kinds_read(feature))
    named = kinds & labels_run_ids.keys()
    if not named:
        return spec
    if len(kinds) > 1:
        return (
            f"this step reads the label kinds {sorted(kinds)} and the request "
            f"names a variant for {sorted(named)}. A run reads one labels variant, "
            f"so name none of them in labels_run_ids"
        )
    (kind,) = named
    run_id = labels_run_ids[kind]
    if run_id not in set(labels_rows(ds, kind)["run_id"]):
        return (
            f"labels_run_ids names the variant {run_id!r} for the kind {kind!r}, "
            f"and the dataset holds no such variant of it"
        )
    return replace(spec, labels_run_id=run_id)


_NAME_THE_TRACKS_STEP: Final = (
    'Pin the step to one with "tracks": {"step": <id>}, naming the step that '
    "produces it, and add that step to the recipe if it is not there: a step whose "
    "output exists is complete"
)
"""How a recipe answers which tracks variant a feature reads."""


def _pinned_without_identity(
    step: FeatureStepSpec,
    spec: StepSpec,
    scope_dependent: bool,
    fits: bool,
    reach: Reach | None,
) -> _Resolution:
    """The resolution of a pinned step whose reads name no variant.

    A pinned step takes its identity from its pin and does not run, so a variant
    it leaves unnamed is no refusal.
    """
    return _Resolution(
        step=PlannedStep(
            step_id=step.id,
            kind="feature",
            runs=step.feature,
            spec=spec,
            run_id=None,
            storage_name=spec.storage_name,
            parallelizable=feature_parallelizable(spec.feature),
        ),
        scope_dependent=scope_dependent,
        fits=fits,
        reach=reach,
    )


def _ambiguous_tracks_problem(
    step_id: str, where: str, ambiguous: AmbiguousTracksVariant, remedy: str
) -> Problem:
    """A problem at *where* for a step that reads tracks and names no variant."""
    group, sequence = ambiguous.entry
    listing = ", ".join(repr(variant) for variant in ambiguous.variants)
    message = (
        f"this step does not say which tracks variant to read, and the dataset "
        f"holds {len(ambiguous.variants)} of (group={group!r}, "
        f"sequence={sequence!r}): {listing}. {remedy}"
    )
    return Problem(step_id, where, message)


def _unresolved_feature(
    step: FeatureStepSpec, spec: StepSpec, because: str
) -> PlannedStep:
    """The record of a feature step whose identity is unresolved for *because*."""
    return PlannedStep(
        step_id=step.id,
        kind="feature",
        runs=step.feature,
        spec=spec,
        run_id=None,
        storage_name=spec.storage_name,
        reason=IdentityUnresolved(step=step.id, because=because),
        parallelizable=feature_parallelizable(spec.feature),
    )


def _without_tracklets_problem(
    step: FeatureStepSpec, where: str, lacking: Sequence[tuple[Entry, str]]
) -> Problem:
    """A problem at *where* for a step that follows ids over *lacking* rows.

    Each is an entry and the tracks variant whose row records that ``id`` does
    not follow an animal, so a difference, a window or a group over one id mixes
    animals.
    """
    entries = list(dict.fromkeys(entry for entry, _ in lacking))
    sample = ", ".join(str(entry) for entry in entries[:MISSING_SAMPLE])
    more = len(entries) - MISSING_SAMPLE
    if more > 0:
        sample += f" and {more} more"
    variants = sorted({variant for _, variant in lacking})
    noun = "variant" if len(variants) == 1 else "variants"
    named = ", ".join(repr(variant) for variant in variants)
    verb = "records" if len(variants) == 1 else "record"
    count = "1 entry" if len(entries) == 1 else f"{len(entries)} entries"
    return Problem(
        step.id,
        where,
        f"{step.feature} needs ids that name one animal over time, and tracks "
        f"{noun} {named} {verb} none for {count}: {sample}. Read tracks that "
        "carry tracklets, or use a step that reads each row alone",
    )


_RESOLVED_ALIKE: Final = (
    "with params, inputs and run arguments that name one run on this dataset"
)
"""Why two steps that validate as two runs resolve to one."""


def _shared_run_problems(
    recipe: Recipe, step: FeatureStepSpec, resolved: Mapping[str, ResolvedStep]
) -> list[Problem]:
    """A problem at *step*'s inputs for each run that several of them resolve to."""
    runs = {
        other.id: other.feature if isinstance(other, FeatureStepSpec) else other.kind
        for other in recipe.steps
    }
    return one_run_problems(step, resolved, runs, alike=_RESOLVED_ALIKE)


def _resolve_op_step(
    ds: Dataset,
    recipe: Recipe,
    step: OpStepSpec,
    *,
    target: frozenset[Entry],
    resolved: Mapping[str, ResolvedStep],
    scoped: _ScopedConversion | None = None,
    cameras_named: Mapping[Entry, frozenset[str]],
) -> _Resolution:
    """One op step's identity, asked of the op rather than reconstructed.

    An op step covers its whole scope or none of it, so its entries are settled
    before its identity is -- which is what ``assign-arenas`` needs, its run
    identifier covering the arena layouts of the entries in its scope.
    """
    op_cls = op_class_for_kind(step.kind)
    if op_cls is None:  # pragma: no cover - validation resolves every kind first
        raise KeyError(f"no registered op is named {step.kind!r}")
    spec = resolve_step_spec(
        recipe,
        step.id,
        resolved,
        entries=_op_scope(
            step.kind, target, scoped=scoped, cameras_named=cameras_named
        ),
    )
    # The step runs under the params it is planned under, so a value it takes
    # from the training it names is in its spec.
    trained = _trained_values(recipe, step, op_cls.model_reference, resolved)
    spec = replace(spec, params={**spec.params, **trained})
    params = build_step_op_params(spec)
    try:
        planned_tracks = _planned_tracks_variant(recipe, step, params, resolved)
    except IdentityDeferred as exc:
        return _Resolution(
            step=PlannedStep(
                step_id=step.id,
                kind="op",
                runs=step.kind,
                spec=spec,
                run_id=None,
                parallelizable=op_cls.parallelizable,
                reason=IdentityUnresolved(step=step.id, because=exc.because),
            )
        )
    if planned_tracks is not None:
        # The step runs under the params it is planned under, so the variant it
        # names is the one its labels are placed on.
        spec = replace(spec, params={**spec.params, "tracks_run_id": planned_tracks})
        params = build_step_op_params(spec)
    # Refused here as well as in ``run_op``, because a plan that cannot be run is
    # worth saying so before anything is enqueued. The scope is the one the step
    # will run under, and the message comes from the same checker the runner
    # uses. A plan and a run refuse the same scope in the same words.
    scope = resolve_op_scope(ds, op_cls, spec.entries)
    check_scope_takes(
        step.kind, op_cls.scope_takes, scope, scope_camera=op_cls.scope_camera
    )
    try:
        identity = op_cls().plan_identity(ds, params, scope)
    except IdentityDeferred as exc:
        return _Resolution(
            step=PlannedStep(
                step_id=step.id,
                kind="op",
                runs=step.kind,
                spec=spec,
                run_id=None,
                parallelizable=op_cls.parallelizable,
                reason=IdentityUnresolved(step=step.id, because=exc.because),
            )
        )
    except SourceTableRefused as refused:
        # The step reports it from the rows it reads, unless a conversion above
        # it stores their tables first (:func:`~.source_refusals.
        # source_table_problems`). Either way it has no identity yet.
        return _Resolution(
            step=PlannedStep(
                step_id=step.id,
                kind="op",
                runs=step.kind,
                spec=spec,
                run_id=None,
                parallelizable=op_cls.parallelizable,
                reason=IdentityUnresolved(step=step.id, because=str(refused)),
            )
        )
    except ValueError as exc:
        if step.kind != ConvertLabelsOp.kind:
            raise
        # The variant is minted from the converter's own params, which the
        # step's params name and which only build here, and from the tracks
        # variant the labels are placed on.
        problem = Problem(
            step.id,
            "params.tracks_run_id"
            if isinstance(exc, TracksPlacementRefused)
            else "params.params",
            str(exc),
        )
        return _Resolution(
            step=PlannedStep(
                step_id=step.id,
                kind="op",
                runs=step.kind,
                spec=spec,
                run_id=None,
                parallelizable=op_cls.parallelizable,
                reason=IdentityUnresolved(step=step.id, because=problem.message),
            ),
            problems=(problem,),
        )
    return _Resolution(
        step=PlannedStep(
            step_id=step.id,
            kind="op",
            runs=step.kind,
            spec=spec,
            run_id=identity.run_id,
            parallelizable=op_cls.parallelizable,
            tracks_variant=identity.tracks_variant,
            model_run_id=identity.model_run_id,
            labels_variant=identity.labels_variant,
            labels_kind=str(getattr(params, "kind", ""))
            if identity.labels_variant
            else "",
            artifact=_op_artifact(step.kind, identity, params),
        )
    )


def _op_currency(
    ds: Dataset, step: OpStepSpec, base: PlannedStep, view: ArtifactView
) -> tuple[PlannedStep, ArtifactView]:
    """Ask a complete chained op whether the tables it wrote are still current.

    A variant that covers the step's target reads complete, whatever its source
    tables hold now. An op that compares what it wrote with its sources
    (:attr:`~mosaic.core.pipeline.ops.Op.compares_written_tables`) names the
    entries it would write again, and the step reads ``complete-but-drifted``
    with those entries as its drift work. The step is marked so that its drift is
    work, as a feature's is.
    """
    op_cls = op_class_for_kind(step.kind)
    if op_cls is None or not op_cls.compares_written_tables:
        return base, view
    base = replace(base, currency_checked=True)
    if view.status not in COMPLETE_STATUSES or not base.tracks_variant:
        return base, view
    stale = _stale_tables(ds, op_cls, base, base.spec.entries) & view.coverage.target
    if not stale:
        return base, view
    return base, replace(
        view,
        status="complete-but-drifted",
        drift=tuple(sorted(set(view.drift) | stale)),
    )


def _stale_tables(
    ds: Dataset, op_cls: type[Op[Params]], planned: PlannedStep, entries: Scope
) -> frozenset[Entry]:
    """The entries of *entries* whose table in the variant of *planned* is stale.

    None where a source row keeps no table to compare with. The plan reports the
    step for it.
    """
    try:
        return op_cls().stale_entries(
            ds,
            build_step_op_params(planned.spec),
            resolve_op_scope(ds, op_cls, entries),
            planned.tracks_variant,
        )
    except SourceTableRefused:
        return frozenset()


_ENTRY_SCOPED_KINDS: Final[Mapping[ArtifactKind, frozenset[ArtifactKind]]] = {
    "media-variant": frozenset({"media-variant"}),
    "frame-predictions": frozenset({"frame-predictions", "frame-run"}),
    "frame-selection": frozenset({"frame-selection", "tracks-variant"}),
}
"""The kinds whose inventory record names only the entries of the scan's scope.

Each maps to the kinds that :func:`coverage_against` reads to measure it. The record
of a feature run or a tracks variant names every row of the run, whatever the scope.
"""


def _untracked_cameras(
    graph: Recipe,
    untracked: frozenset[CameraEntry],
    *,
    named: Mapping[str, str],
    targets: Mapping[str, frozenset[Entry]],
    catalog: DeclarationCatalog,
) -> frozenset[CameraEntry]:
    """Return those of *untracked* that no step of *graph* tracks.

    Args:
        graph: The planned steps.
        untracked: The cameras without tracks.
        named: The camera that each step reading media names.
        targets: The entries of each step.
        catalog: The declarations of the step types.
    """
    if not untracked:
        return untracked
    return untracked - {
        (*entry, named[step.id])
        for step in graph.steps
        if isinstance(step, OpStepSpec)
        and step.id in named
        and catalog[step.kind].produces.writes_tracks
        for entry in targets[step.id]
    }


def _with_held_exclusions(
    ds: Dataset, steps: Sequence[PlannedStep], inv: DatasetInventory
) -> tuple[PlannedStep, ...]:
    """Fill :attr:`PlannedStep.held_exclusions` of each of *steps*.

    *inv* is the view that the steps are planned over, which does not include the
    quarantined entries. Including them there would count a file of one without an
    index row as damage of the step's run. A kind of :data:`_ENTRY_SCOPED_KINDS` is
    read from a scan of its own over the excluded entries.
    """
    excluded = {entry for step in steps for entry in step.excluded_entries}
    kinds: set[ArtifactKind] = set()
    for step in steps:
        if step.excluded_entries and step.artifact is not None:
            kinds |= _ENTRY_SCOPED_KINDS.get(step.artifact.kind, frozenset())
    scoped = (
        scan_inventory(ds, kinds=kinds, scope=Scope(entries=sorted(excluded)))
        if kinds
        else inv
    )
    return tuple(
        replace(
            step,
            held_exclusions=_held_exclusions(
                ds,
                step,
                step.artifact,
                scoped if step.artifact.kind in _ENTRY_SCOPED_KINDS else inv,
            ),
        )
        if step.excluded_entries and step.artifact is not None
        else step
        for step in steps
    )


def _held_exclusions(
    ds: Dataset, step: PlannedStep, ref: ArtifactRef, inv: DatasetInventory
) -> tuple[Entry, ...]:
    """The excluded entries of *step* whose output its run holds, sorted.

    The run holds an entry that has its file and its index row, unless the step would
    compute the entry again: a drifted entry where drift is work, or a stale table of
    an op that compares its tables with their sources. The op is asked here for the
    excluded entries alone, so none of them becomes work of the step.
    """
    held = coverage_against(inv, ref, frozenset()).coverage.present
    held &= frozenset(step.excluded_entries)
    if isinstance(ref, FeatureRunRef | TracksVariantRef):
        held &= inv.rows(ref)
    if step.kind == "feature" or step.currency_checked:
        held -= frozenset(step.drift)
    op_cls = op_class_for_kind(step.runs) if step.currency_checked else None
    if held and op_cls is not None:
        held -= _stale_tables(ds, op_cls, step, Scope(entries=sorted(held)))
    return tuple(sorted(held))


def _trained_values(
    recipe: Recipe,
    step: OpStepSpec,
    declared: ModelReference | None,
    resolved: Mapping[str, ResolvedStep],
) -> dict[str, JsonValue]:
    """The values *step* takes from the training step that its model names.

    A step whose model is a reference to a training step of the recipe takes each
    field of ``declared.trained_fields`` that it omits or states as ``"auto"`` from
    that step's validated params, built from its resolved spec, so an unstated value
    of the training is its op's default. A stated ``null`` is kept, and the step's
    params refuse it. The model is not on disk when the plan is made, and the
    training step states the value. Empty when *step* names no training step of a
    kind that *declared* accepts.

    Raises:
        StepBuildError: The training step's params do not validate.
    """
    if declared is None:
        return {}
    reference = params_step_refs(step.params).get(declared.field)
    if reference is None:
        return {}
    training = recipe.step(reference.step)
    if not isinstance(training, OpStepSpec) or training.kind not in declared.kinds:
        return {}
    from_training = {
        name
        for name in declared.trained_fields
        if name not in step.params or step.params[name] == FROM_TRAINING
    }
    if not from_training:
        return {}
    trained = build_step_op_params(resolve_step_spec(recipe, training.id, resolved))
    return JSON_OBJECT.validate_python(
        trained.model_dump(mode="json", include=from_training)
    )


def _planned_tracks_variant(
    recipe: Recipe,
    step: OpStepSpec,
    params: Params,
    resolved: Mapping[str, ResolvedStep],
) -> str | None:
    """The tracks variant a timed label conversion is planned to place its labels on.

    The labels variant names the tracks variant its labels are placed on, which
    the tracks steps above the conversion write after the plan is made. With no
    ``tracks_run_id`` given and one such step, its planned variant is the one the
    run is to use, and the step is planned and run with it as its
    ``tracks_run_id``. ``None`` leaves the params as they are: a conversion that
    names its variant, one whose converter does not read the tracks, and one with
    no tracks step above it.

    Raises:
        IdentityDeferred: A tracks step above has no identity yet, or several
            write different variants and the step names none.
    """
    if not isinstance(params, ConvertLabelsParams) or params.tracks_run_id is not None:
        return None
    if not ConvertLabelsOp().opens_tracks_files(params):
        return None
    writers = tracks_before_labels(recipe, step.id)
    if not writers:
        return None
    variants = {
        writer: resolved[writer].tracks_variant if writer in resolved else ""
        for writer in writers
    }
    unknown = [writer for writer, variant in variants.items() if not variant]
    if unknown:
        raise IdentityDeferred(
            step.kind,
            f"it places its labels on the tracks that {unknown[0]!r} writes, and "
            "that step has no identity yet. Name the variant with tracks_run_id",
        )
    named = sorted(set(variants.values()))
    if len(named) > 1:
        raise IdentityDeferred(
            step.kind,
            f"the steps above it write {len(named)} tracks variants "
            f"({', '.join(named)}). Name the one to place its labels on with "
            "tracks_run_id",
        )
    return named[0]


def _op_artifact(kind: str, identity: OpIdentity, params: Params) -> ArtifactRef | None:
    """What to look an op step's output up by, or ``None`` when nothing reports it.

    Each op's coverage is asked of the artifact a downstream step would read,
    which is not always the op's own run: what follows a tracker is its
    ``tracks/`` variant, and what follows a training op is its model. Transcode
    has no run-addressed artifact at all -- its derivatives are named by recipe
    and source -- so it is looked up per target. A media variant is a separate
    run with one file per entry. A predict-frames run has one file per entry
    camera of the extraction run that it names, and a select-frames run one file
    per entry of the tracks variant that it names. A score-predictions run is
    one artifact, named by its run. A preparation is its prepared dataset under
    ``models/<kind>/<run_id>/``, which answers for everything like a model.

    ``None`` is honest rather than a gap: an op whose output nothing inventories
    reads as having no coverage answer, where reporting zero would say it had
    never run and invite it to be run again on every pass.
    """
    if identity.tracks_variant:
        return TracksVariantRef(run_id=identity.tracks_variant)
    if identity.model_run_id:
        return TrainedModelRef(op_kind=kind, run_id=identity.model_run_id)
    if identity.labels_variant:
        # Looked up whole rather than by entry: a labels variant covers the
        # annotated entries, which need not be the plan's target, and a partly
        # labelled dataset would otherwise never read as converted.
        return LabelsVariantRef(
            label_kind=str(getattr(params, "kind", "behavior")),
            run_id=identity.labels_variant,
        )
    if kind == "transcode":
        wanted = getattr(params, "target", "analysis")
        return MediaDerivativeRef(
            target="playback" if wanted == "playback" else "analysis"
        )
    if kind == PREPROCESS_KIND:
        return MediaVariantRef(run_id=identity.run_id)
    if kind == "predict-frames":
        return FramePredictionsRef(
            run_id=identity.run_id,
            frames_run_id=str(getattr(params, "frames_run_id", "")),
        )
    if kind == "score-predictions":
        return PredictionScoreRef(run_id=identity.run_id)
    if kind in PREPARED_DATA_KINDS:
        return PreparedDatasetRef(op_kind=kind, run_id=identity.run_id)
    if kind == "select-frames":
        return FrameSelectionRef(
            run_id=identity.run_id,
            source_tracks_run_id=str(getattr(params, "source_tracks_run_id", "")),
        )
    return None


def conversion_view(
    ds: Dataset,
    params: Mapping[str, JsonValue],
    base: PlannedStep,
    inv: DatasetInventory,
    view: ArtifactView,
) -> tuple[ArtifactView, ConversionRemainder | None]:
    """What a ``convert-tracks`` step holds, measured against the raw rows it reads.

    Measured against the tables that exist, a conversion that stopped part way
    would read complete. Its target is instead the entries of the raw rows of its
    format, within the step's scope
    (:func:`~.conversion_remainder.conversion_remainder`), joined with the target
    it was given so that a step reading its variant is never planned over
    entries outside it. An entry that no raw row names is not this step's work and
    reads held.

    The plan measures a step before it runs and a step driver measures it after
    its attempt, through this one function. An attempt that converts every raw
    row of its format therefore reads complete, whatever entries of other formats
    the dataset holds.

    A step whose identity is unresolved, or whose *params* do not build, keeps
    *view*: its problems are reported elsewhere. Otherwise the remainder is
    returned beside the view.
    """
    if base.run_id is None:
        return view, None
    try:
        convert_params = ConvertTracksParams.model_validate(params)
    except ValueError:
        return view, None
    remainder = conversion_remainder(
        ds, convert_params, base.run_id, scope=base.spec.entries
    )
    target = view.coverage.target | remainder.target
    coverage = Coverage[Entry](target=target, present=target - remainder.missing)
    record = inv.record(base.artifact) if base.artifact is not None else None
    status = view.status if record is None else reclassify(record, coverage)
    return replace(view, coverage=coverage, status=status), remainder


def _label_conversion_view(
    ds: Dataset,
    step: OpStepSpec,
    base: PlannedStep,
    inv: DatasetInventory,
    view: ArtifactView,
) -> ArtifactView:
    """What a ``convert-labels`` step holds, measured against the raw files it reads.

    A labels variant is looked up whole, so one that exists reads converted
    however many raw files were scanned after it was written. A raw file that
    the converter selects and no row of the variant names as its source is
    unconverted work (:func:`~.conversion_remainder.label_conversion_remainder`).
    A step with none keeps *view*, so a dataset that is partly annotated still
    reads converted. Otherwise the unconverted files stand in the target beside
    the entries the variant holds, and the step reads partial.

    A step whose variant is not recorded, whose identity is unresolved, or whose
    params do not build keeps *view*: it reads absent, or its problems are
    reported elsewhere. The stand-ins stay out of the tracks universe the plan
    reports, because labels add no entry to it.
    """
    record = inv.record(base.artifact) if base.artifact is not None else None
    if record is None or not base.labels_variant:
        return view
    try:
        params = ConvertLabelsParams.model_validate(step.params)
        remainder = label_conversion_remainder(ds, params, base.labels_variant)
    except ValueError:
        return view
    if not remainder.missing:
        return view
    coverage = Coverage[Entry](
        target=remainder.target, present=remainder.target - remainder.missing
    )
    return replace(view, coverage=coverage, status=reclassify(record, coverage))


def _conversion_adds(
    remainders: Mapping[str, ConversionRemainder], universe: frozenset[Entry]
) -> dict[str, ConversionAdds]:
    """What each measured conversion brings that *universe* does not hold.

    A step whose remainder adds no entry and names no unnamed file is left out.
    """
    adds: dict[str, ConversionAdds] = {}
    for step_id, remainder in remainders.items():
        named = (remainder.target - remainder.unnamed) - universe
        if named or remainder.unnamed:
            adds[step_id] = ConversionAdds(
                entries=named, unnamed_files=len(remainder.unnamed)
            )
    return adds


def _conversion_lost(
    remainders: Mapping[str, ConversionRemainder],
) -> dict[str, frozenset[Entry]]:
    """The entries each measured conversion has yet to convert, by step id.

    The entries that the raw rows name and no table answers for, within the
    scope the remainder was measured over. The stand-in of a file that names no
    sequence is not one, so it is left out, as is a step with none.
    """
    return {
        step_id: lost
        for step_id, remainder in remainders.items()
        if (lost := remainder.missing - remainder.unnamed)
    }


def _growth_notes(
    steps: Sequence[PlannedStep],
    inv: DatasetInventory,
    *,
    targets: Mapping[str, frozenset[Entry]],
    skip: frozenset[str],
) -> tuple[GrowthNote, ...]:
    """The feature steps that read an earlier run over fewer entries than their target.

    A run covers the entries its invocations asked for
    (:meth:`~.params.RunParams.asked_scope`) and the entries its index rows
    name. It is not measured over the target the way
    :func:`~.inventory.scan.feature_run_target` measures it, since that returns
    the whole target for a run recorded as asked for every entry, which is the
    run to find.

    The run read is a finished one whose covered entries within the step's target
    are a non-empty, strict subset of it, so an entry the run covered and the
    dataset has since dropped counts for nothing. For a scope-free step it is the
    step's own run. A scope-dependent step makes a run of its own over its target,
    and the run read is the newest other finished run of its storage. A step whose
    own run already exists reads it and makes nothing, so it is not noted. A step
    in *skip* and a step whose identity is unresolved are left out.

    Reads the inventory the plan holds and no file.
    """
    finished: dict[FeatureRunRef, str] = {}
    for record in inv.of_kind("feature"):
        if isinstance(record.ref, FeatureRunRef) and record.finished_at:
            finished[record.ref] = record.finished_at
    by_storage: dict[str, list[FeatureRunRef]] = {}
    for ref in finished:
        by_storage.setdefault(ref.name, []).append(ref)

    notes: list[GrowthNote] = []
    for step in steps:
        if step.kind != "feature" or step.step_id in skip or step.run_id is None:
            continue
        own = FeatureRunRef(name=step.storage_name, run_id=step.run_id)
        if step.scope_dependent:
            if own in finished:
                continue
            others = [ref for ref in by_storage.get(own.name, []) if ref != own]
            if not others:
                continue
            read = max(others, key=lambda ref: (finished[ref], ref.run_id))
        elif own in finished:
            read = own
        else:
            continue
        target = targets[step.step_id]
        record = inv.record(read)
        covered = run_covered_entries(
            None if record is None else record.params, inv.rows(read), target
        )
        if covered and covered < target:
            notes.append(
                GrowthNote(
                    step=step.step_id,
                    read_run_id=read.run_id,
                    covered=len(covered),
                    target=len(target),
                    made_run_id=own.run_id if step.scope_dependent else None,
                    asked_all=(
                        step.scope_dependent
                        or record is None
                        or record.params is None
                        or record.params.scope.asked_all
                    ),
                )
            )
    return tuple(notes)


_CONVERSION_ROOTS: Final[dict[str, str]] = {
    ConvertTracksOp.kind: "tracks_raw",
    ConvertLabelsOp.kind: "labels_raw",
}
"""The raw root each conversion op reads its format's rows from."""


def _conversion_source_problems(
    ds: Dataset, step: OpStepSpec, *, identified: bool
) -> list[Problem]:
    """A problem at a conversion step that would find no raw row to convert.

    A conversion reads the rows a scan recorded, and an unscanned dataset would
    plan cleanly and fail when the step runs. A ``convert-labels`` step whose
    converter selects none of its format's rows fails the same way. Its
    selection is checked only when the step's identity resolved (*identified*),
    because converter params that do not build are already a problem there.
    Reads the raw index and writes nothing.
    """
    root = _CONVERSION_ROOTS.get(step.kind)
    if root is None:
        return []
    source_format = step.params.get("source_format")
    if not isinstance(source_format, str) or not source_format:
        return []
    if source_format not in _raw_formats(ds, root):
        message = (
            f"{root}/index.csv has no row of source format {source_format!r}; "
            f"scan the dataset's sources first (mosaic scan), or name the format "
            f"the scan recorded"
        )
        return [Problem(step.id, "params.source_format", message)]
    if step.kind == ConvertLabelsOp.kind and identified:
        return _label_selection_problems(ds, step)
    return []


def _label_selection_problems(ds: Dataset, step: OpStepSpec) -> list[Problem]:
    """A problem at a ``convert-labels`` step whose converter selects no raw row."""
    # A step reference has no value until the walk resolves it, and the selection
    # reads none of the fields that hold one.
    referenced = params_step_refs(step.params)
    params = ConvertLabelsParams.model_validate(
        {name: value for name, value in step.params.items() if name not in referenced}
    )
    rows = ds.label_rows_to_convert(params.kind, params.source_format, params.params)
    if not rows.empty:
        return []
    message = (
        f"the {params.source_format!r} label converter selects no row of "
        f"labels_raw/index.csv with the params {dict(params.params)}; name a "
        f"selection that matches a scanned file"
    )
    return [Problem(step.id, "params.params", message)]


def _raw_formats(ds: Dataset, root: str) -> set[str]:
    """The ``src_format`` values that a raw index records, empty when it is absent.

    The index is read through the process's verified view, as a plan reads every index.
    """
    from mosaic.core.pipeline.index_commit import read_index_frame

    try:
        path = ds.get_root(root) / "index.csv"
    except KeyError:
        return set()
    frame = read_index_frame(path)
    if "src_format" not in frame.columns:
        return set()
    return {str(cell).strip() for cell in frame["src_format"]}


_ANALYSIS_DERIVATIVES: Final = MediaDerivativeRef(target="analysis")
"""The artifact of a ``transcode`` step whose target is ``analysis``."""

_ADD_AN_ANALYSIS_TRANSCODE: Final = (
    'Add the step {"id": "transcode", "type": "op", "kind": "transcode", '
    '"params": {"target": "analysis"}} and "after": ["transcode"] on this step'
)


def _untranscoded_media_problems(
    ds: Dataset,
    recipe: Recipe,
    step: OpStepSpec,
    planned_step: PlannedStep,
    *,
    catalog: DeclarationCatalog,
    planned: Mapping[str, PlannedStep],
) -> list[Problem]:
    """A problem at *step*'s ``after`` for its entries awaiting an analysis transcode.

    An op whose declaration sets ``reads_media``
    (:class:`~.compatibility.ConsumerDecl`) reads one camera of each entry, and a
    camera whose media requires an analysis transcode resolves to its analysis
    derivative. The plan chooses and routes that camera as the run does
    (:func:`~mosaic.core.pipeline.entry_cameras.route_cameras_read`) and reports
    the entries refused with
    :class:`~mosaic.core.media.facts_columns.AnalysisDerivativeMissingError`,
    naming the camera of an entry of several. The run reports every other
    routing failure, and every entry that it cannot read at one camera.

    The check is skipped for a step that names a media variant in ``media``,
    which it reads in place of the derivative. It is skipped for a step with a
    ``transcode`` step of target ``analysis`` among its ancestors, and for a
    complete step, which does not run.
    """
    if not catalog.entries[step.kind].consumes.reads_media:
        return []
    if step.params.get(MEDIA_FIELD) or planned_step.is_complete:
        return []
    above = ancestors_of(recipe, step.id) - {step.id}
    if any(planned[parent].artifact == _ANALYSIS_DERIVATIVES for parent in above):
        return []
    entries = planned_step.spec.entries.entry_pairs
    if not entries:
        return []
    camera = step.params.get("camera", "")
    shared: dict[Entry, FileNotFoundError] = {}
    try:
        media = ds.media_scope(sorted(entries), shared=shared)
    except FileNotFoundError:
        return []
    decided = route_cameras_read(
        media, camera if isinstance(camera, str) else "", scoped=True
    )
    held = Counter(item.entry for item in media.cameras)
    awaiting: dict[Entry, str] = {}
    for key, error in decided.unrouted.items():
        if not isinstance(error, AnalysisDerivativeMissingError):
            continue
        read = decided.named[key]
        several = held[read.entry] > 1
        awaiting[read.entry] = f" camera {read.camera}" if several else ""
    if not awaiting:
        return []
    named = ", ".join(
        f"{entry}{awaiting[entry]}" for entry in sorted(awaiting)[:MISSING_SAMPLE]
    )
    if len(awaiting) > MISSING_SAMPLE:
        named += f" and {len(awaiting) - MISSING_SAMPLE} more"
    counted = (
        "1 entry requires an analysis transcode and has"
        if len(awaiting) == 1
        else f"{len(awaiting)} entries require an analysis transcode and have"
    )
    unordered = _analysis_transcodes(recipe, excluding=step.id)
    fix = (
        f'Add "after": ["{unordered[0]}"] on this step, so that transcode runs first'
        if unordered
        else _ADD_AN_ANALYSIS_TRANSCODE
    )
    message = (
        f"{counted} no analysis derivative, which {step.kind} reads in place of "
        f"the original: {named}. {fix}"
    )
    return [Problem(step.id, "after", message)]


def _analysis_transcodes(recipe: Recipe, *, excluding: str) -> list[str]:
    """The ids of *recipe*'s ``transcode`` steps that make the analysis derivative.

    Read from the recipe rather than the plan, because a step outside the
    checked step's ancestry may not be planned yet. The rule is
    :func:`_op_artifact`'s: every target but ``playback`` makes ``analysis``.
    """
    return sorted(
        other.id
        for other in recipe.steps
        if isinstance(other, OpStepSpec)
        and other.kind == "transcode"
        and other.params.get("target", "analysis") != "playback"
        and other.id != excluding
    )


@dataclass(frozen=True, slots=True)
class ArtifactView:
    """What the dataset holds for one step, measured against that step's target."""

    coverage: Coverage[Entry]
    status: ArtifactStatus
    drift: tuple[Entry, ...] = ()
    finished: bool = False
    linked_only: frozenset[Entry] = frozenset()
    """The present entries that only a linked dataset holds.

    Filled for a feature run and a tracks variant, and empty for every other
    kind.
    """
    unrecorded: frozenset[Entry] = frozenset()
    """The target's entries whose file has no index row, in a run that is damaged.

    Filled for a feature run whose status is ``inconsistent``, which no attempt is
    writing, so the entries are the step's work: the run serves or computes each
    and records its row. Empty for every other kind, and for a run in progress,
    whose files are ahead of its rows.
    """
    refit: FitDrift | None = None
    """What changed under the run's fit, ``None`` while the inputs of its fit
    are unchanged, and for every kind but a feature run.
    """

    @property
    def refit_wire(self) -> RefitWire | None:
        """:attr:`refit` as a plan names it, which no request asked for."""
        return None if self.refit is None else refit_wire(self.refit, asked=False)

    @property
    def held(self) -> int:
        """How much of the target this artifact answers for.

        A complete artifact answers for all of it, including the kinds whose
        coverage is not keyed by entry at all -- counting a trained model's
        covered entries would report a finished model as zero, and read every run
        that produced one as having made no progress.
        """
        if self.status in COMPLETE_STATUSES:
            return len(self.coverage.target)
        return len(self.coverage.covered)


def coverage_against(
    inv: DatasetInventory, ref: ArtifactRef | None, target: frozenset[Entry]
) -> ArtifactView:
    """What the dataset already holds for one step, measured against its target.

    The coverage is rebuilt against the *plan's* target rather than reported as
    the inventory measured it, because those are two questions: an inventory
    measures a run against the entries that its invocations asked for, and a
    plan measures it against the entries this submission asks for.

    A kind not addressed by entry -- a trained model, a media derivative --
    reports ``covers_all`` instead, which is what a single artifact answering for
    everything means. Reading its entry coverage would report a complete model as
    zero of ninety.

    A media variant is keyed by entry and camera, and the coverage here by entry. An
    entry is covered when every camera that the variant's record owes for it has a row
    and a file. The status is measured over the cameras
    (:func:`_variant_cameras`), so an entry with only some of them written makes the
    step ``partial``, though the coverage does not count it.

    A predict-frames run is measured over the target's entries in its
    extraction run (:func:`_predicted_entries`), and a select-frames run over
    the target's entries in its tracks variant (:func:`_selected_entries`). The
    rows of either name only the entries that the run was asked for and do not
    bound the target. A scope naming one more entry of the extraction run or
    variant reads short.
    """
    record = inv.record(ref) if ref is not None else None
    if record is None:
        return ArtifactView(
            coverage=Coverage[Entry](target=target, present=frozenset()),
            status="absent",
        )
    linked_only: frozenset[Entry] = frozenset()
    cameras: Coverage[CameraEntry] | None = None
    if isinstance(ref, FeatureRunRef | TracksVariantRef):
        coverage = Coverage[Entry](
            target=target,
            present=cast("frozenset[Entry]", record.coverage.present),
            covers_all=record.coverage.covers_all,
        )
        linked_only = frozenset(
            entry for entry in coverage.present if entry in record.linked_only
        )
    elif isinstance(ref, MediaVariantRef):
        held = inv.coverage(ref)
        cameras = _variant_cameras(held, target)
        coverage = Coverage[Entry](
            target=target, present=_entries_of(held.present) - _entries_of(held.missing)
        )
    elif isinstance(ref, FramePredictionsRef):
        coverage = Coverage[Entry](
            target=target, present=_predicted_entries(inv, ref, record, target)
        )
    elif isinstance(ref, FrameSelectionRef):
        coverage = Coverage[Entry](
            target=target, present=_selected_entries(inv, ref, record, target)
        )
    else:
        coverage = Coverage[Entry](
            target=target, present=frozenset(), covers_all=record.coverage.is_satisfied
        )
    # Re-derived rather than taken from the record, and the two are not the same
    # answer: the record's status is measured against the entries the run was
    # asked for, and this one against the entries the submission asks for. A run
    # with every entry it was asked for reads complete to an inventory and is
    # short of a scope naming one more. The record's status would then report a
    # step as done while its coverage said two of three.
    status = (
        reclassify(record, coverage) if cameras is None else reclassify(record, cameras)
    )
    return ArtifactView(
        coverage=coverage,
        status=status,
        drift=record.drift,
        finished=bool(record.finished_at),
        linked_only=linked_only,
        unrecorded=(
            frozenset(entry for entry in target if entry in record.orphan_files)
            if isinstance(ref, FeatureRunRef) and status == "inconsistent"
            else frozenset()
        ),
        refit=record.refit,
    )


def _entries_of(cameras: frozenset[CameraEntry]) -> frozenset[Entry]:
    """Return the entries that *cameras* name."""
    return frozenset((group, sequence) for group, sequence, _ in cameras)


def _variant_cameras(
    held: Coverage[CameraEntry], target: frozenset[Entry]
) -> Coverage[CameraEntry]:
    """Return a media variant's coverage of the cameras of *target*'s entries.

    Args:
        held: The coverage of the variant's record, whose target is the cameras that
            the variant owes.
        target: The entries that the step is planned over.

    Returns:
        The coverage of the owed cameras. An entry that the record does not name owes
        one camera without a name, which no variant of it holds.
    """
    unnamed = target - _entries_of(held.target)
    return Coverage(
        target=frozenset(
            (group, sequence, camera)
            for group, sequence, camera in held.target
            if (group, sequence) in target
        )
        | frozenset((group, sequence, "") for group, sequence in unnamed),
        present=held.present,
    )


def _predicted_entries(
    inv: DatasetInventory,
    ref: FramePredictionsRef,
    record: AnyRecord,
    target: frozenset[Entry],
) -> frozenset[Entry]:
    """Return the entries that the predict-frames run *ref* answers for.

    An entry of the extraction run is present when every camera that its frames
    rows name has a finished predictions row and its file. The op reuses an
    entry under the same rule. An entry of *target* outside the extraction run
    is present too, because the op skips it and has nothing to write.

    Args:
        inv: The inventory, which contains the extraction run's records.
        ref: The predict-frames run.
        record: The run's record.
        target: The entries that the step is planned over.

    Returns:
        The present entries, which may include entries outside *target*.
    """
    written = inv.coverage(ref).present.difference(record.unfinished_rows)
    cameras = _extraction_cameras(inv, ref.frames_run_id)
    predicted = frozenset(
        entry
        for entry, names in cameras.items()
        if all((*entry, camera) in written for camera in names)
    )
    return predicted | (target - cameras.keys())


def _selected_entries(
    inv: DatasetInventory,
    ref: FrameSelectionRef,
    record: AnyRecord,
    target: frozenset[Entry],
) -> frozenset[Entry]:
    """Return the entries that the select-frames run *ref* answers for.

    An entry that the source variant's rows name is present when it has a
    finished selections row and its file. The op reuses an entry under the same
    rule. An entry of *target* that the variant has no row for is present too,
    because the op skips it and has nothing to write.

    Args:
        inv: The inventory, which contains the source variant's record.
        ref: The select-frames run.
        record: The run's record.
        target: The entries that the step is planned over.

    Returns:
        The present entries, which may include entries outside *target*.
    """
    written = inv.coverage(ref).present.difference(record.unfinished_rows)
    variant = inv.rows(TracksVariantRef(run_id=ref.source_tracks_run_id))
    return (written & variant) | (target - variant)


def _extraction_cameras(
    inv: DatasetInventory, frames_run_id: str
) -> dict[Entry, frozenset[str]]:
    """Return the cameras that the rows of an extraction run name, by entry.

    The rows are read from every frame-run record of *frames_run_id*, whatever
    its method directory.

    Args:
        inv: The inventory, which contains the extraction run's records.
        frames_run_id: The extraction run.

    Returns:
        Each entry that the run's rows name, mapped to its cameras.
    """
    cameras: dict[Entry, set[str]] = {}
    for record in inv.records:
        ref = record.ref
        if isinstance(ref, FrameRunRef) and ref.run_id == frames_run_id:
            for group, sequence, camera in inv.rows(ref):
                cameras.setdefault((group, sequence), set()).add(camera)
    return {entry: frozenset(names) for entry, names in cameras.items()}


_Narrower = Literal["request", "step", "both"]
"""Which scope of a conversion step selects nothing it can read."""


@dataclass(frozen=True, slots=True)
class _ScopedConversion:
    """What a request scope and a step scope make of a ``convert-tracks`` step.

    Attributes:
        handed: The scope the op is handed, the effective scope of the step. The
            entries *selected* names, or the effective scope itself when a raw
            row of the format names no sequence, because only reading such a
            file lists its entries.
        selected: The entries the effective scope selects among the raw rows of
            the format that name a sequence.
        unnamed_rows: Whether a raw row of the format names no sequence.
        unreadable_by: ``None`` when the effective scope selects a raw row that
            names a sequence or leaves a file that names none to be read. Else
            the scope that selects nothing the run can read: the request scope,
            the step scope, or ``"both"`` when only the two together do.
    """

    handed: Scope
    selected: frozenset[Entry]
    unnamed_rows: bool
    unreadable_by: _Narrower | None = None


def _scoped_conversions(
    ds: Dataset,
    recipe: Recipe,
    request_scope: Scope | None,
    step_scopes: Mapping[str, Scope],
) -> dict[str, _ScopedConversion]:
    """What the request scope and each step scope make of every conversion step."""
    found: dict[str, _ScopedConversion] = {}
    for step in recipe.steps:
        if isinstance(step, OpStepSpec):
            scoped = _scoped_conversion(
                ds, step, request_scope, step_scopes.get(step.id)
            )
            if scoped is not None:
                found[step.id] = scoped
    return found


def _scoped_conversion(
    ds: Dataset,
    step: OpStepSpec,
    request_scope: Scope | None,
    step_scope: Scope | None,
) -> _ScopedConversion | None:
    """Resolve a request scope and a step scope against a conversion's raw rows.

    The effective scope is what both select, and either alone narrows it. It
    resolves as :func:`~mosaic.core.pipeline.ops.resolve_op_scope` resolves a
    scope for an op that reads its raw sources: against those rows and not the
    media index, which a dataset with no tracks lacks and which leaves out every
    raw entry not yet converted. ``None`` for a step of an op that does not read
    its raw sources, for a step that neither scope narrows, and for a step whose
    params do not build, which reports its own problem.
    """
    if not _reads_raw_sources(step.kind):
        return None
    narrowers = [
        (name, scope)
        for name, scope in (("request", request_scope), ("step", step_scope))
        if scope is not None and not scope.is_unset
    ]
    if not narrowers:
        return None
    try:
        params = ConvertTracksParams.model_validate(step.params)
    except ValueError:
        return None
    sources = ds.track_conversion_sources(params.source_format)

    def selected_by(scope: Scope) -> frozenset[Entry]:
        selects = resolve_op_scope(ds, ConvertTracksOp, scope).selector.selecting()
        return frozenset(entry for entry in sources.entries if selects(entry))

    def reads_a_file(scope: Scope) -> bool:
        return any(
            unnamed_file_selected(
                scope,
                params.source_format,
                sources.file_groups[file],
                params.group_from,
            )
            for file in sources.files
        )

    effective = narrowers[0][1]
    for _, scope in narrowers[1:]:
        effective = scope_of_both(effective, scope)
    # A conversion reads no camera of a scope.
    if effective.addresses_cameras:
        effective = Scope(entries=sorted(effective.entry_pairs or ()))
    selected = selected_by(effective)
    unreadable_by: _Narrower | None = None
    if not selected and not reads_a_file(effective):
        alone = [
            name
            for name, scope in narrowers
            if not selected_by(scope) and not reads_a_file(scope)
        ]
        unreadable_by = (
            "both" if not alone else "request" if "request" in alone else "step"
        )
    unnamed_rows = bool(sources.files)
    handed = effective if unnamed_rows else Scope(entries=sorted(selected))
    return _ScopedConversion(
        handed=handed,
        selected=selected,
        unnamed_rows=unnamed_rows,
        unreadable_by=unreadable_by,
    )


def _nothing_left(intended: frozenset[Entry], left: frozenset[Entry]) -> bool:
    """Whether a step has an intended set of entries and nothing left of it."""
    return bool(intended) and not left


def _op_scope(
    kind: str,
    target: frozenset[Entry],
    linked_only: frozenset[Entry] = frozenset(),
    scoped: _ScopedConversion | None = None,
    *,
    cameras_named: Mapping[Entry, frozenset[str]],
) -> Scope:
    """What an op step of *kind* is asked to cover.

    An op that takes no scope is given none, whatever the graph is narrowed to.
    A training step reads a prepared directory, and the plan's entries name a
    coverage it cannot act on. Handing it one is refused by
    :func:`~mosaic.core.pipeline.ops.check_scope_takes`, in the planner and
    again in the runner.

    An op that declares ``per_entry`` is not asked for the entries of
    *linked_only*, which only a linked dataset's output covers: each entry's
    output depends on that entry alone, and the linked one is already computed.
    An entry that this dataset's own output covers stays in its scope, and the
    op's own reuse gate skips it. A target that a link covers whole is asked
    for whole: such a step is complete unless its record is damaged, and a
    scope naming no entry would read as unset.

    An op that declares ``entries_from_sources`` is given no scope while its
    step's scopes are unset. With one set (*scoped*) it is given the entries that
    scope selects among its raw rows, or the scope itself when a raw row of its
    format names no sequence, which only the run can expand.

    Every other op step is all-or-nothing. An op that reads a scope reads the
    whole of it, and the target therefore goes through unnarrowed by what is
    already covered.

    Under a scope that names cameras (*cameras_named*), an op that declares
    ``scope_camera = "narrows"`` is handed the named cameras of its entries, and
    every other op the entries.
    """
    op_cls = op_class_for_kind(kind)
    if plans_without_scope(kind):
        return Scope() if scoped is None else scoped.handed
    per_entry = op_cls is not None and op_cls.per_entry
    asked = sorted(target - linked_only or target) if per_entry else sorted(target)
    if cameras_named and op_cls is not None and op_cls.scope_camera == "narrows":
        cameras = [
            (group, sequence, camera)
            for group, sequence in asked
            for camera in sorted(cameras_named[group, sequence])
        ]
        return Scope(entries=cameras) if cameras else Scope()
    return _named(asked)


def _entries_for(
    step: Step,
    resolution: _Resolution,
    target: frozenset[Entry],
    view: ArtifactView,
    scoped: _ScopedConversion | None = None,
    *,
    cameras_named: Mapping[Entry, frozenset[str]],
) -> Scope:
    """What this step should be asked to compute, already narrowed.

    A step must not re-request its whole scope, so a scope-free feature is asked
    for the remainder. **A ``scope_dependent`` one is asked for all of it**, and
    that is not an oversight: its identity *is* its scope, so running it over the
    remainder would produce a different run from the one that was planned -- a
    fit over 31 sequences under the name of a fit over 120.

    An op step is all-or-nothing for the same reason turned around, and one that
    takes no scope is asked for nothing at all. An op that declares
    ``per_entry`` is asked for its target less the entries that only a linked
    dataset's output covers. :func:`_op_scope` decides all three.

    The completeness branch is not the same test as an empty remainder, and the
    case that separates them is a global fit: one artifact answers for every
    entry, so it is complete over a scope naming an entry it never saw, and its
    *missing* set names that entry all the same. Asking it to compute the entry
    would ask it to be a different artifact.

    A complete feature step whose run drifted inside its target is asked for
    those entries (:func:`_drift_work`), which ``run_feature`` recomputes under
    the same run id. A step that is not complete is asked for them too, with its
    missing entries: ``run_feature`` serves or recomputes only the entries it is
    asked for, so a cached entry that drifted and is left out stays stale until
    a later run, which then reads the step ``complete-but-drifted``.

    A feature run that ended with a file and no index row is asked for that
    entry too, since the step's remainder would otherwise leave its row unwritten.
    ``run_feature`` serves the file and records the row, or computes the entry
    again.
    """
    if isinstance(step, OpStepSpec):
        return _op_scope(
            step.kind, target, view.linked_only, scoped, cameras_named=cameras_named
        )
    if resolution.scope_dependent:
        return _named(sorted(target))
    if view.status in COMPLETE_STATUSES:
        return _named(list(_drift_work("feature", view.status, view.drift, target)))
    drifted = set(view.drift) & target
    return _named(sorted(view.coverage.missing | view.unrecorded | drifted))


def _as_indexed(ds: Dataset, step: Step, scope: Scope) -> Scope:
    """*scope* with each nameless entry under the key that the media index holds.

    A plan names such an entry by the stem of its file, and a tracker or an
    ``infer-*`` op finds the media of an entry by its key in the index. An entry
    that the index holds under that very name keeps it. Every other step keeps
    *scope*. ``preprocess`` records the entries of its scope as given, and a batch
    refuses the blank sequence of the key.
    """
    entries = scope.entries or []
    if not (
        isinstance(step, OpStepSpec)
        and reads_media(step.kind)
        and any(not entry[0] for entry in entries)
    ):
        return scope
    keys = {label: key for key, held in _own_labels(ds).items() for label in held}
    if not keys:
        return scope
    pairs: set[Entry] = set()
    cameras: set[CameraEntry] = set()
    for entry in entries:
        group, sequence = keys.get((entry[0], entry[1]), (entry[0], entry[1]))
        if len(entry) == 3:
            cameras.add((group, sequence, entry[2]))
        else:
            pairs.add((group, sequence))
    return Scope(entries=sorted(cameras) if cameras else sorted(pairs))


def _own_labels(ds: Dataset) -> dict[Entry, set[Entry]]:
    """The labels of each nameless entry that name no other entry of the media index."""
    labels = nameless_labels(ds)
    if not labels:
        return labels
    indexed = ds.media_scope_names(label for held in labels.values() for label in held)
    return {key: held - indexed.keys() for key, held in labels.items()}


def _part_camera_problems(
    ds: Dataset,
    graph: Recipe,
    expanded: _ExpandedSteps,
    scoped: Covered,
    *,
    cameras_named: Collection[Entry],
    exempt: Collection[str],
    submitted: bool,
) -> list[Problem]:
    """A problem at each step whose scope names some cameras of a nameless entry.

    An op reads such an entry by its key in the media index, which covers every
    camera under it (:func:`_as_indexed`), so a scope can name all of them or none.

    Args:
        ds: The dataset planned.
        graph: The steps as they run, one per camera where the plan expands them.
        expanded: The steps, with the entries of each.
        scoped: The entries that the step scopes leave a step.
        cameras_named: The entries that the scope names a camera of. One of a
            nameless entry is a problem of its own.
        exempt: The steps that do not run.
        submitted: Whether the plan is of a submitted request. Its submission was
            refused for a camera left out, so one is missing now because it was
            added since.
    """
    origins = expanded.expansion.origins()
    asked: dict[str, set[Entry]] = {}
    for step in graph.steps:
        if (
            not isinstance(step, OpStepSpec)
            or step.id in exempt
            or not reads_media(step.kind)
        ):
            continue
        name = origins.get(step.id, (step.id, ""))[0]
        entries = scoped(name, expanded.intended[step.id])
        asked.setdefault(name, set()).update(entries)
    if not any(not entry[0] for entries in asked.values() for entry in entries):
        return []

    labels = _own_labels(ds)
    problems: list[Problem] = []
    for name, entries in asked.items():
        for key in sorted(split_nameless(labels, entries)[1]):
            if not labels[key].isdisjoint(cameras_named):
                continue
            named, left = (
                listed([entry_token(*label) for label in sorted(held)], MISSING_SAMPLE)
                for held in (labels[key] & entries, labels[key] - entries)
            )
            cameras = "cameras of one recording with no group and sequence name"
            renaming = "give the videos a sequence name and index the media again."
            if submitted:
                message = (
                    f"step {name!r} covers {named} without {left}, which are "
                    f"{cameras}, and a camera of it was added since the request was "
                    "submitted. The step reads them by one key of the media index, "
                    "so it cannot leave one out. Submit again to cover every "
                    f"camera, or {renaming}"
                )
            else:
                message = (
                    f"step {name!r} is scoped to {named} without {left}, which are "
                    f"{cameras}. The step reads them by one key of the media index, "
                    "so a scope names all of them or none. Name every camera, or "
                    f"{renaming}"
                )
            problems.append(Problem(name, "scope", message))
    return problems


def _named(entries: list[Entry]) -> Scope:
    """*entries* as a selector, or an unset one where the list is empty.

    An empty narrowing has always meant "everything in scope" here, and the
    caller reads it through :attr:`Scope.is_unset`. Naming no entry explicitly
    is what a step covering nothing would say, and no step says it.
    """
    return Scope(entries=entries) if entries else Scope()


def _reason_for(
    base: PlannedStep,
    parents: tuple[str, ...],
    planned: Mapping[str, PlannedStep],
    view: ArtifactView,
    *,
    kind: Literal["feature", "op"],
) -> Reason | None:
    """Why this step is not simply running.

    Precedence, and each level answers a different question. An unresolved
    identity comes first, because nothing below it means anything. A step that is
    already complete has no reason at all, whatever is above it. Otherwise the
    graph comes before the artifact: a step whose parents are short cannot be
    expected to hold what they have not produced.

    A complete step with drift work (:func:`_drift_work`) waits only on its
    parents. Its coverage is whole and is not short. An entry whose file has no
    row is counted short with the missing ones. A media variant with only some
    cameras of an entry written is short too, while it covers no entry.
    """
    if base.reason is not None:
        return base.reason
    coverage = view.coverage
    has_drift_work = bool(
        _drift_work(
            kind,
            view.status,
            view.drift,
            coverage.target,
            currency_checked=base.currency_checked,
        )
    )
    if view.status in COMPLETE_STATUSES and not has_drift_work:
        return None
    blocking = tuple(
        parent
        for parent in parents
        if parent in planned and not planned[parent].is_complete
    )
    if blocking:
        return DepsIncomplete(blocking=blocking)
    if (coverage.covered or view.status == "partial") and not has_drift_work:
        missing = tuple(sorted(coverage.missing | view.unrecorded))
        return CoverageShort(
            covered=len(coverage.covered - view.unrecorded),
            target=len(coverage.target),
            missing=missing[:MISSING_SAMPLE],
        )
    return None

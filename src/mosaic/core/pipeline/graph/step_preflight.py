"""What a step checks before it does any work, and how it says no.

A step that is about to compute something is the last party in a position to
notice that what it is about to read is not what was intended. Nothing is
re-planning the graph while it runs -- that is the price of deciding the whole
thing at submit -- so the observation moves to the party that cares, which is the
consumer, at its own start.

**Coverage counts cannot detect wrongness.** A hundred and twenty parquets of NaN
is a hundred and twenty of a hundred and twenty, and no count will ever notice.
That is the single weakness of deriving status from the record, and it is why
these checks are here: each is a predicate that already exists somewhere, run
where a refusal is still free. A general check registry, and any check that reads
the data itself, wait for a third caller.

A refusal is an ordinary failure carrying a reason, not a new terminal status;
:mod:`mosaic.core.pipeline.refusal` says why.

**``allow_partial`` answers exactly one of these.** A shortfall is a question
about *how much*, and a person may decide to proceed over less. A digest that
does not match, a version that moved, a variant that disagrees, an upstream
that produced nothing and a ``device`` that names a card the step was not
leased are not questions about how much, and no flag here unlocks them.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Final

from mosaic.core.entry import entry_token
from mosaic.core.scope import Scope
from mosaic.runlog import dropped_entry_order

from ..manifest import MixedTrackSchemas, refuse_mixed_track_schemas
from ..refusal import StepRefused
from ..gpu_lease import leased_card, names_another_card
from ..index import feature_index_path, feature_rows
from ..track_space import (
    TablesRead,
    TrackSpaceRefused,
    refuse_unsupported_track_space,
    upstream_track_spaces,
    variant_track_spaces,
)
from ..track_universe import run_carries_z, run_is_track_shaped
from ..tracks_index import AmbiguousTracksVariant
from .model import (
    BOUND_STATUS,
    COMPLETE_STATUSES,
    TRACKS_INPUT,
    FeatureStepSpec,
    Recipe,
)
from .plan import (
    MISSING_SAMPLE,
    Plan,
    PlannedStep,
    RecipeRefused,
    expansion_awaited,
    in_expansion,
    narrow_to_step_scope,
    step_target,
    unscoped_expansion_target,
)
from .resolve import build_step_feature, named_views, tracks_read, views_params
from .step_ids import split_step_id
from .topo import topological_order
from .validate import RecipeInvalid
from .wire import Problem

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence

    from mosaic.core.dataset import Dataset
    from mosaic.core.entry import Entry
    from mosaic.core.json_value import JsonValue
    from mosaic.core.spaces import TrackSpace
    from mosaic.runlog import DroppedEntry

    from ..labels_index import AmbiguousLabelsVariant
    from .cameras import RecordedExpansionUnreadable, UnsettledVariant
    from .compatibility import DeclarationCatalog
    from .conversion_remainder import UnnamedFiles


__all__ = [
    "emptied_parent_message",
    "emptied_parents",
    "refuse_emptied_parent",
    "refuse_unresolved_parents",
    "CoverageShortfall",
    "RecipeRefusedAtStep",
    "labels_variant_refusal",
    "parents_dropped_in_scope",
    "preflight",
    "recipe_invalid_refusal",
    "refuse_mixed_reads",
    "refuse_mixed_schemas",
    "track_space_refusals",
    "EarlierResultKept",
    "named_entries",
]


class CoverageShortfall(StepRefused):
    """A step cannot be run over everything it was planned for.

    Raised rather than proceeded through, because for a ``scope_dependent`` step
    it is a scientific question rather than a maintenance one: a model fitted on
    89 sequences is a different model from one fitted on 90, and mosaic says so
    by giving it a different name. Proceeding is a decision, and
    ``allow_partial`` is where that decision is recorded.
    """

    def __init__(
        self,
        step_id: str,
        covered: int,
        target: int,
        detail: str,
        *,
        entry_scoped: bool = False,
        message: str = "",
    ) -> None:
        self.covered: int = covered
        self.target: int = target
        consequence = (
            "A later run of the step computes them under the same run id once its "
            "parents hold them"
            if entry_scoped
            else "Its identity covers the set it was fitted on. This is a "
            "different run from the one planned"
        )
        if not message:
            message = (
                f"step {step_id!r} would run over {covered} of {target} entries: "
                f"{detail}. {consequence}. Pass allow_partial to proceed "
                f"deliberately, or complete the steps above it first."
            )
        super().__init__(
            "coverage_shortfall",
            step_id,
            message,
            {"covered": covered, "target": target, "detail": detail},
        )


def named_entries(entries: Sequence[Entry]) -> str:
    """The first of *entries* by name, and how many more there are."""
    named = ", ".join(entry_token(*entry) for entry in entries[:MISSING_SAMPLE])
    if len(entries) > MISSING_SAMPLE:
        named += f" and {len(entries) - MISSING_SAMPLE} more"
    return named


_RUN_REMEDY: Final = (
    "Restore the rows and run again, leave the entries out of the request's scope, "
    "or pass allow_partial to go on with the earlier result."
)


class EarlierResultKept(CoverageShortfall):
    """A step found an input without rows for entries that hold a result of its run.

    Raised inside the step's attempt, which records it, so the step ends failed
    in every driver and the steps below it do not run. The result is left in
    place.
    """

    def __init__(
        self,
        step_id: str,
        kept: Sequence[Entry],
        target: int,
        *,
        remedy: str = _RUN_REMEDY,
    ) -> None:
        self.kept: tuple[Entry, ...] = tuple(kept)
        many = len(kept) != 1
        counted = f"{len(kept)} entries" if many else "1 entry"
        named = named_entries(kept)
        message = (
            f"step {step_id!r} found an input with no rows for {counted} that "
            f"already {'hold' if many else 'holds'} a result: {named}. The earlier "
            f"result is still in place and indexed, though the step cannot compute "
            f"it from the present inputs. {remedy}"
        )
        super().__init__(
            step_id,
            target - len(kept),
            target,
            f"an input holds no rows for {counted} with an earlier result: {named}",
            message=message,
        )

    def with_remedy(self, remedy: str) -> "EarlierResultKept":
        """The same refusal for a caller whose options differ."""
        return EarlierResultKept(self.step_id, self.kept, self.target, remedy=remedy)


class RecipeRefusedAtStep(StepRefused):
    """A step that this dataset refuses when the step re-plans itself.

    The dataset can change after submit, as when an op of the graph writes the
    tracks that a later step reads. A problem found then refuses the step it
    names, and its attempt records the problems as a submission's refusal lists
    them.

    Attributes:
        plan: The step's plan, holding only the problems at this step.
    """

    def __init__(self, step_id: str, plan: Plan) -> None:
        self.plan: Plan = plan
        problems: list[JsonValue] = [problem.as_json() for problem in plan.problems]
        message = str(RecipeRefused(plan))
        super().__init__("recipe_refused", step_id, message, {"problems": problems})

    @property
    def problems(self) -> tuple[Problem, ...]:
        """The problems at this step, in the order the plan found them."""
        return self.plan.problems


def recipe_invalid_refusal(
    step_id: str, invalid: RecipeInvalid | RecordedExpansionUnreadable
) -> StepRefused:
    """Return the refusal that *invalid* is for *step_id*.

    The recipe a request saved no longer validates, or the ids that the request
    recorded are no longer those of the recipe's steps, which every step of the
    request meets. The refusal carries the problems as a refused submission lists
    them.
    """
    found = (
        invalid.problems
        if isinstance(invalid, RecipeInvalid)
        else (Problem("", "step_executions", str(invalid)),)
    )
    problems: list[JsonValue] = [problem.as_json() for problem in found]
    return StepRefused("recipe_invalid", step_id, str(invalid), {"problems": problems})


def preflight(
    ds: Dataset,
    plan: Plan,
    step_id: str,
    *,
    allow_partial: bool = False,
    parents_failed: Collection[DroppedEntry] = (),
) -> None:
    """Refuse *step_id* if what it is about to read is not what was intended.

    Args:
        ds: The dataset, for the checks that read the tracks index.
        plan: This step's graph, resolved against *ds* moments ago.
        step_id: The step about to run.
        allow_partial: Whether a shortfall has been answered.
        parents_failed: The entries that the commits of the parents' batches report
            as dropped. Those of a parent's own index and run count as entries that
            parent failed, whatever the index holds of them.

    Raises:
        StepRefused: Carrying the reason and the numbers behind it.
    """
    planned = plan.step(step_id)
    _refuse_card_device(planned)
    refuse_emptied_parent(plan, planned)
    _refuse_empty_upstream(plan, planned, allow_partial=allow_partial)
    _refuse_variant_disagreement(ds, plan, planned)
    if not allow_partial:
        refuse_shortfall(
            plan, planned, failed=_failed_by_parent(ds, plan, planned, parents_failed)
        )


def refuse_mixed_schemas(
    ds: Dataset,
    step_id: str,
    *,
    recipe: Recipe | None = None,
    tracks_run_id: str | None = None,
    scope: Scope | None = None,
    only: str | None = None,
    bound: Collection[str] = (),
    pinned_variants: Mapping[str, str] | None = None,
    unsettled: Mapping[str, UnsettledVariant] | None = None,
) -> None:
    """Refuse tracks tables a recipe would read that it cannot read as one.

    ``trex_v1``'s spatial columns are centimetres and its ``X`` is a head
    position, so mixing one with a ``mosaic_v1`` table is mixing units and
    landmarks. The predicate is the loader's own, called here so the refusal
    arrives before the work rather than partway through it.

    **An unpinned reader is asked of the whole dataset.** A feature step that
    reads the tracks with neither a ``tracks`` reference nor *tracks_run_id*
    hashes every entry's variant, whatever its scope: the term a feature
    identifier carries for the tables it reads is scope-free, so that a
    scope-free feature gets one identifier for every scope. Over such a
    reader both checks read every entry. A mixture of families raises
    ``schema_family_mismatch`` here instead of an exception out of the middle
    of a hash, naming the request's ``tracks_run_id`` and a ``tracks``
    reference as the two ways out, and an entry of two variants raises
    ``variant_ambiguous``, because no identity of the reader is defined.

    **Otherwise the variant a step reads is the only question.** Given
    *tracks_run_id*, the family check reads that variant over *scope* alone.
    Given none, a recipe whose tracks readers all carry a ``tracks`` reference
    has nothing to ask here: each of those steps reads the variant its reference
    resolves to, which :func:`refuse_mixed_reads` checks once the plan has
    resolved it. A step that reads no tracks, such as a tracker or a converter,
    adds no family, so a sweep over entries of two families passes. With no
    *recipe* the given *tracks_run_id* and *scope* are checked, whatever reads
    them.

    Args:
        ds: The dataset whose tracks rows, with those of its links, to read.
        step_id: The step that refuses, empty for a submission. An empty one
            names the first unpinned reader in a ``variant_ambiguous`` refusal.
        recipe: The recipe whose feature steps read the tracks. ``None`` checks
            the families of the variant *tracks_run_id* names, over *scope*.
        tracks_run_id: The request's variant, ``None`` for none.
        scope: What the request covers, ``None`` for everything.
        only: Ask about this step's reading alone, as a step does at its start.
        bound: The steps a request binds or pins to a run. Neither is
            executed, so neither reads tracks.
        pinned_variants: The variant of each step that the plan pinned to one
            (:attr:`CameraExpansion.pinned_variants`). :func:`refuse_mixed_reads`
            checks these steps.
        unsettled: The steps of the plan's expansion that have no one variant to read.

    Raises:
        StepRefused: ``schema_family_mismatch`` or ``variant_ambiguous``.
    """
    unsettled = unsettled or {}
    for name, unread in unsettled.items():
        if unread.refused and name not in bound and only in (None, name):
            raise StepRefused(
                "variant_ambiguous",
                step_id or name,
                f"step {name!r} has no one tracks variant to read: {unread.because}.",
                {
                    "entry": list(unread.entry or ()),
                    "variants": list(unread.variants),
                    "steps": [name],
                },
            )
    settled = {*bound, *(pinned_variants or {}), *unsettled}
    readers = (
        unpinned_readers(recipe, only, settled)
        if recipe is not None and tracks_run_id is None
        else ()
    )
    try:
        if readers:
            refuse_mixed_track_schemas(ds)
        elif recipe is None or tracks_run_id is not None:
            refuse_mixed_track_schemas(ds, tracks_run_id=tracks_run_id, scope=scope)
    except MixedTrackSchemas as exc:
        raise StepRefused(
            "schema_family_mismatch",
            step_id,
            f"{exc}\n{_mixed_families_advice(readers)}" if readers else str(exc),
            {"steps": list(readers)} if readers else None,
        ) from exc
    if not readers:
        return
    from ..tracks_index import select_variant_rows, tracks_rows, unpinned_candidates

    try:
        rows = unpinned_candidates(ds, tracks_rows(ds), warn=False)
        _ = select_variant_rows(rows, None)
    except AmbiguousTracksVariant as ambiguous:
        raise _variant_ambiguous(step_id or readers[0], readers, ambiguous) from None


def _readers_phrase(readers: Sequence[str]) -> str:
    """The subject and verb of a sentence about *readers*: ``step 'a' reads``."""
    steps = ", ".join(repr(reader) for reader in readers)
    return f"step {steps} reads" if len(readers) == 1 else f"steps {steps} read"


def _mixed_families_advice(readers: Sequence[str]) -> str:
    """What to do about *readers* that read tracks of two families without a variant."""
    return (
        f"{_readers_phrase(readers)} the tracks without naming a variant, so every entry's variant "
        "is read. Name one for the request with tracks_run_id (--tracks-run-id), "
        'or pin the step to the step that produces it with "tracks": {"step": <id>}.'
    )


def refuse_mixed_reads(
    ds: Dataset,
    recipe: Recipe,
    planned: Mapping[str, PlannedStep],
    *,
    targets: Mapping[str, frozenset[Entry]],
    exempt: Collection[str],
) -> None:
    """Refuse a step whose own variants hold tables of incompatible schemas.

    The check :func:`refuse_mixed_schemas` leaves for the steps that name their
    variant with a ``tracks`` reference, or that the plan pinned to one, and for those
    that read several cameras over variants. The plan has resolved what each reads, so
    each is asked about its variants over its own target and nothing else, the views
    of a step together: a dataset holding another family beside them, in other entries
    or in the same ones, is no business of the step. A reference to a producer whose
    identity is unresolved names no variant and no rows, so it asks nothing, and the
    step's own plan at its start asks again.

    Args:
        ds: The dataset whose tracks rows, with those of its links, to read.
        recipe: The recipe planned.
        planned: Each step's plan, keyed by step id.
        targets: The target entries of each step to check, keyed by step id. A
            step with no key is not checked.
        exempt: The steps a request binds or pins to a run. Neither is executed,
            so neither reads tracks.

    Raises:
        StepRefused: ``schema_family_mismatch``, naming the step.
    """
    asked: set[tuple[tuple[str, ...], frozenset[Entry]]] = set()
    for step in topological_order(recipe):
        if (
            not isinstance(step, FeatureStepSpec)
            or step.id in exempt
            or step.id not in targets
        ):
            continue
        read = tracks_read(step, planned[step.id].spec)
        variants = tuple(variant for variant in read.variants if variant)
        target = targets[step.id]
        if not variants or not target or (variants, target) in asked:
            continue
        asked.add((variants, target))
        try:
            refuse_mixed_track_schemas(
                ds, view_variants=variants, scope=Scope(entries=sorted(target))
            )
        except MixedTrackSchemas as exc:
            named = ", ".join(repr(variant) for variant in variants)
            noun = "variant" if len(variants) == 1 else "variants"
            detail: dict[str, JsonValue] = (
                {"variant": variants[0]}
                if len(variants) == 1
                else {"variants": list(variants)}
            )
            raise StepRefused(
                "schema_family_mismatch",
                step.id,
                f"step {step.id!r} reads tracks {noun} {named}. {exc}",
                detail,
            ) from exc


def track_space_refusals(
    ds: Dataset,
    recipe: Recipe,
    planned: Mapping[str, PlannedStep],
    *,
    catalog: DeclarationCatalog,
    targets: Mapping[str, frozenset[Entry]],
    exempt: Collection[str],
) -> dict[str, TrackSpaceRefused]:
    """The feature steps that would read tracks in a space they do not compute in.

    The plan-time half of the check ``run_feature`` makes: one refusal and one
    message for both. A step's spaces are those of the tracks tables it selects,
    through each recorded schema's space, and for each step it reads through
    ``inputs`` as tracks, ``world_m`` when its stored run carries ``Z`` and the
    spaces of the tracks behind that run. The variants and the runs of the views of
    a step that reads several cameras count likewise, a run only when it is
    track-shaped. Each variant is read once per target, however many steps reach
    it.

    **What is not on disk yet is skipped**, and the step's own plan at its start
    checks it: a variant an op of the same recipe mints has no rows, and a parent
    without a run id or whose run holds no output has no footer. A schema this
    process does not register says nothing. An entry holding two variants under
    an unpinned reader records nothing, because the step's identity reports it,
    and neither does a variant of two schema families, which
    :func:`refuse_mixed_reads` refuses.

    Args:
        ds: The dataset to read the tracks index and the stored runs of.
        recipe: The recipe planned.
        planned: Each step's plan, keyed by step id.
        catalog: The declarations of the step types.
        targets: Each step's target entries, keyed by step id.
        exempt: The steps a request binds or pins to a run. Neither is executed,
            so neither reads anything.

    Returns:
        The refusal of each refused step, keyed by step id, in topological order.
    """
    refusals: dict[str, TrackSpaceRefused] = {}
    read: TablesRead = {}
    for step in topological_order(recipe):
        if not isinstance(step, FeatureStepSpec) or step.id in exempt:
            continue
        declared = catalog[step.feature]
        if not declared.track_spaces:
            continue
        target = targets[step.id]
        reads = tracks_read(step, planned[step.id].spec)
        try:
            spaces = _tracks_spaces(ds, reads.variants, target, read)
        except MixedTrackSchemas:
            # Refused by name, with its step, in refuse_mixed_reads.
            continue
        # A view over a run shows the spaces of one that is track-shaped, as in
        # build_manifest, whether or not the feature asks for that shape.
        if declared.consumes.requires_track_shape or reads.runs:
            try:
                spaces |= _stored_input_spaces(
                    ds, step, planned, reads.runs, target, read
                )
            except MixedTrackSchemas as mixed:
                refusals[step.id] = TrackSpaceRefused(
                    step.feature,
                    frozenset(declared.track_spaces),
                    frozenset(),
                    unreadable=mixed,
                )
                continue
        try:
            refuse_unsupported_track_space(
                frozenset(declared.track_spaces), step.feature, spaces
            )
        except TrackSpaceRefused as refused:
            refusals[step.id] = refused
    return refusals


def _tracks_spaces(
    ds: Dataset,
    variants: Sequence[str | None],
    target: frozenset[Entry],
    read: TablesRead,
) -> frozenset[TrackSpace]:
    """The spaces of the tracks tables of *variants*, empty when there are none.

    *read* holds the spaces already read for a variant over a target, so steps
    sharing both read the tracks index once.
    """
    spaces: set[TrackSpace] = set()
    for variant in variants:
        spaces |= variant_track_spaces(ds, variant, target, read)
    return frozenset(spaces)


def _stored_input_spaces(
    ds: Dataset,
    step: FeatureStepSpec,
    planned: Mapping[str, PlannedStep],
    view_runs: Sequence[tuple[str, str]],
    target: frozenset[Entry],
    read: TablesRead,
) -> frozenset[TrackSpace]:
    """The spaces of the stored runs that *step* reads through ``inputs`` or views.

    ``world_m`` for a run whose output carries ``Z``, and the spaces of the tracks
    behind each run (:func:`~..track_space.upstream_track_spaces`). Those of an
    input are read over *target*, and those of a view over the entries of *target*
    that its run holds, as in ``build_manifest``. A parent without a run is
    skipped, and so is a run of *view_runs* that is not track-shaped, which may
    write no tracks at all.
    """
    runs: list[tuple[str, str, frozenset[Entry]]] = []
    for item in step.inputs:
        if item == TRACKS_INPUT:
            continue
        parent = planned[item.step]
        if parent.run_id:
            runs.append((parent.storage_name, parent.run_id, target))
    for storage, run_id in view_runs:
        if run_is_track_shaped(ds, storage, run_id):
            rows = feature_rows(ds, storage, run_id=run_id)
            held = frozenset(zip(rows["group"], rows["sequence"], strict=True))
            runs.append((storage, run_id, target & held))
    spaces: set[TrackSpace] = set()
    for storage, run_id, entries in runs:
        if run_carries_z(ds, storage, run_id):
            spaces.add("world_m")
        spaces |= upstream_track_spaces(ds, storage, run_id, entries, read)
    return frozenset(spaces)


def unpinned_readers(
    recipe: Recipe, only: str | None, bound: Collection[str]
) -> tuple[str, ...]:
    """The executed feature steps of *recipe* reading the tracks with no variant.

    A step with a ``CameraViews`` field is not one of them: its views name the
    variants that it reads.
    """
    return tuple(
        step.id
        for step in recipe.steps
        if isinstance(step, FeatureStepSpec)
        and TRACKS_INPUT in step.inputs
        and step.tracks is None
        and step.id not in bound
        and (only is None or step.id == only)
        and not views_params("feature", step.feature, step.params)
    )


def _variant_refusal(
    step_id: str,
    readers: Sequence[str],
    noun: str,
    entry: tuple[str, str],
    variants: Sequence[str],
    field: str,
    flag: str,
    reference: str,
    detail: dict[str, JsonValue],
) -> StepRefused:
    """The ``variant_ambiguous`` refusal of steps that read *noun* they cannot choose.

    Names the entry that holds *variants*, the request *field* (and its CLI
    *flag*) that names one, and the step *reference* that pins the read to the
    step producing it. *detail* carries the entry, the variants and the steps.
    """
    group, sequence = entry
    listing = ", ".join(repr(variant) for variant in variants)
    return StepRefused(
        "variant_ambiguous",
        step_id,
        f"{_readers_phrase(readers)} the {noun} without naming a variant, and the "
        f"dataset holds {len(variants)} of (group={group!r}, "
        f"sequence={sequence!r}): {listing}. Name one for the request with "
        f"{field} ({flag}), or pin the step to the step that "
        f"produces it with {reference}.",
        {
            "entry": [group, sequence],
            **detail,
            "variants": list(variants),
            "steps": list(readers),
        },
    )


def _variant_ambiguous(
    step_id: str, readers: Sequence[str], ambiguous: AmbiguousTracksVariant
) -> StepRefused:
    return _variant_refusal(
        step_id,
        readers,
        "tracks",
        ambiguous.entry,
        ambiguous.variants,
        "tracks_run_id",
        "--tracks-run-id",
        '"tracks": {"step": <id>}',
        {},
    )


def labels_variant_refusal(
    step_id: str, ambiguous: AmbiguousLabelsVariant
) -> StepRefused:
    """The ``variant_ambiguous`` refusal of a step that reads labels it cannot choose.

    Names the entry that holds two labeled variants of the kind, the variants,
    and the two ways a request answers: ``labels_run_ids`` for the kind, or a
    ``labels`` reference to the ``convert-labels`` step that writes the variant.
    """
    kind = ambiguous.kind or "<kind>"
    return _variant_refusal(
        step_id,
        [step_id],
        f"{kind!r} labels",
        ambiguous.entry,
        ambiguous.variants,
        "labels_run_ids",
        f"--labels-run-id {kind}=<variant>",
        '"labels": {"step": <id>}',
        {"kind": ambiguous.kind},
    )


def refuse_shortfall(
    plan: Plan,
    planned: PlannedStep,
    *,
    failed: Mapping[str, frozenset[Entry]] | None = None,
) -> None:
    """Refuse a step whose inputs do not cover what it was planned over.

    A ``scope_dependent`` step is measured against its inputs' coverage, and the
    asymmetry with a step computed per entry is the point: a scope-free step running
    over 89 of 90 entries produces 89 correct outputs under the identifier they
    belong to, and the ninetieth arrives later under the same one. A scope-dependent
    step running over 89 produces *one* artifact that is not the artifact anyone
    asked for, under a name saying it is. A step computed per entry is refused only
    for the entries of its target that its parents' commits report as dropped
    (*failed*), whatever the coverage of its parents says: it never reads the entry
    its parent lost, and a loss reported to the run must not pass unread.

    A step that reads several cameras asks each camera's step for less than its
    own target (:func:`_view_targets`), and names that step with what it lacks.

    Measured against the step's own target (:func:`~.plan.step_target`) and the
    entries that a conversion it reads has yet to convert
    (:func:`_awaiting_conversion`), since the plan's scope can lack them: it holds
    the entries that have a table, and those of videos without one only where the
    recipe tracks. A parent read through ``inputs`` or ``tracks``
    must hold every entry of it. A parent read otherwise -- through a params
    reference such as templates or a label map, or by ``after`` alone
    (:attr:`~.plan.PlannedStep.status_parents`) -- answers for the whole of
    what it was planned over, and must only be complete: a test-scoped step
    reads a model fitted on the training entries.

    *failed* names, by parent, the entries that parent reports as failed. They
    lack whatever the parent's coverage says of them: a parent whose commit
    dropped an entry may still read as holding it. For a parent read entry by
    entry only those in the step's target count.

    The entries lacking are the union over the parents, each named once. A
    parent read entry by entry lacks only entries of the target. A parent read
    otherwise and incomplete refuses the step whichever entries it lost, and
    names them even where they lie outside the target. The step covers the
    entries of its target that are not listed, so the count in the refusal
    agrees with the list.
    """
    if (
        planned.kind != "feature"
        or not build_step_feature(planned.spec).scope_dependent
    ):
        _refuse_parents_dropped(plan, planned, failed or {})
        return
    target = step_target(planned, plan) | _awaiting_conversion(plan, planned)
    by_status = frozenset(planned.status_parents)
    stacked = planned.stacked_parents
    reported = failed or {}
    views = _view_targets(plan, planned)
    lacking: dict[str, frozenset[Entry]] = {}
    if stacked:
        found = _lacking_stack(plan, stacked, target)
        lost = target & frozenset(
            entry for parent in stacked for entry in reported.get(parent, ())
        )
        if found is not None or lost:
            lacking[" and ".join(stacked)] = (found or frozenset()) | lost
    for parent in planned.parents:
        if parent in stacked:
            continue
        entry_by_entry = parent not in by_status
        asked = views.get(parent, target)
        found = _lacking(plan, parent, asked, entry_by_entry=entry_by_entry)
        lost = reported.get(parent, frozenset())
        if entry_by_entry:
            lost &= asked
        if found is not None or lost:
            lacking[parent] = (found or frozenset()) | lost
    if not lacking:
        return
    missing = frozenset(entry for entries in lacking.values() for entry in entries)
    detail = (
        "; ".join(
            f"parent {parent!r} is incomplete: missing {_sampled(entries)}"
            for parent, entries in lacking.items()
        )
        if views or missing - target
        else f"missing {_sampled(missing)}"
    )
    raise CoverageShortfall(planned.step_id, len(target - missing), len(target), detail)


def _read_entry_by_entry[T](
    planned: PlannedStep, by_parent: Mapping[str, Iterable[T]]
) -> Iterator[T]:
    """What *by_parent* holds of the parents that *planned* reads entry by entry.

    A parent read otherwise (a params reference, ``after``) is no entry's input.
    The views of a step that reads several cameras are read entry by entry.
    """
    by_status = frozenset(planned.status_parents)
    for parent, items in by_parent.items():
        if parent not in by_status:
            yield from items


def _parents_dropped_in_target(
    plan: Plan, planned: PlannedStep, failed: Mapping[str, frozenset[Entry]]
) -> frozenset[Entry]:
    """The entries of *planned*'s target that the parents it reads entry by entry lost.

    *failed* names, by parent, the entries that parent's commit reports as dropped.
    """
    return frozenset(_read_entry_by_entry(planned, failed)) & step_target(planned, plan)


def _refuse_parents_dropped(
    plan: Plan, planned: PlannedStep, failed: Mapping[str, frozenset[Entry]]
) -> None:
    """Refuse a step computed per entry whose target holds an entry its parents lost."""
    lost = _parents_dropped_in_target(plan, planned, failed)
    if not lost:
        return
    target = step_target(planned, plan)
    raise CoverageShortfall(
        planned.step_id,
        len(target - lost),
        len(target),
        f"the commits of its parents report {_sampled(lost)} as dropped",
        entry_scoped=True,
    )


def _view_targets(plan: Plan, planned: PlannedStep) -> dict[str, frozenset[Entry]]:
    """What a step that reads several cameras asks of each camera's step.

    Empty for any other step, and for a camera's step that has no entries of its
    own, which is asked for the reader's whole target. A camera's step is asked
    for the reader's entries that its camera has, those that a conversion above it
    has yet to convert among them, and each raw file that names no sequence, of a
    conversion above it, that the reader's step scope could select an entry of.
    """
    if not views_params("feature", planned.spec.feature, planned.spec.params):
        return {}
    target = step_target(planned, plan)
    awaiting = _awaiting_conversion(plan, planned)
    scope = plan.step_scope(planned.step_id)
    found: dict[str, frozenset[Entry]] = {}
    for view in planned.data_parents:
        if view in planned.status_parents or not in_expansion(plan, view):
            continue
        _, files = _conversions_above(plan, (view,))
        found[view] = (target & unscoped_expansion_target(plan, view)).union(
            awaiting & expansion_awaited(plan, view),
            *(unnamed.selected(scope) for unnamed in files),
        )
    return found


def _conversions_above(
    plan: Plan, parents: Iterable[str]
) -> tuple[frozenset[Entry], list[UnnamedFiles]]:
    """What the conversions of *parents* and above them have yet to convert.

    Found through the parents that each step reads entry by entry. A parent read
    otherwise (a params reference, ``after``) carries no entry of a conversion.

    Returns:
        The entries that the raw rows name and no table answers for, and the
        pending files that name no sequence.
    """
    awaiting: set[Entry] = set()
    files: list[UnnamedFiles] = []
    seen: set[str] = set()
    pending = list(parents)
    while pending:
        step_id = pending.pop()
        if step_id in seen:
            continue
        seen.add(step_id)
        awaiting |= plan.conversion_lost.get(step_id, frozenset())
        if step_id in plan.conversion_unnamed:
            files.append(plan.conversion_unnamed[step_id])
        step = plan.step(step_id)
        pending.extend(
            parent for parent in step.parents if parent not in step.status_parents
        )
    return frozenset(awaiting), files


def _awaiting_conversion(plan: Plan, planned: PlannedStep) -> frozenset[Entry]:
    """The entries that a conversion above *planned* has yet to convert.

    Found through the parents *planned* reads entry by entry, whether it
    reads the conversion's tracks itself or the output of a step that does,
    within the step's own scope (:func:`_conversions_above`). The entries are
    those the raw rows name and no table answers for, and the stand-in of each
    pending file that names no sequence, when the step's scope could select an
    entry of it: only reading such a file lists its entries, so the step is
    measured over the file. An id of an expanded step awaits the entries that the
    expansion gives it (:func:`~.plan.expansion_awaited`), and each such file,
    whose cameras nothing names. The plan measured each conversion once
    (:attr:`~.plan.Plan.conversion_lost` and :attr:`~.plan.Plan.conversion_unnamed`),
    so this reads no raw row.
    """
    if not plan.conversion_lost and not plan.conversion_unnamed:
        return frozenset()
    awaiting, files = _conversions_above(
        plan,
        (parent for parent in planned.parents if parent not in planned.status_parents),
    )
    if in_expansion(plan, planned.step_id):
        awaiting &= expansion_awaited(plan, planned.step_id)
    narrowed = plan.step_scope(planned.step_id)
    found = narrow_to_step_scope(awaiting, narrowed)
    return found.union(*(unnamed.selected(narrowed) for unnamed in files))


def _dropped_by_parent(
    ds: Dataset,
    plan: Plan,
    planned: PlannedStep,
    dropped: Collection[DroppedEntry],
) -> dict[str, tuple[DroppedEntry, ...]]:
    """The entries of *dropped* that each parent of *planned* wrote its rows for.

    A dropped entry belongs to a parent when it names the parent's own run, in the
    parent's own index where the parent's rows live in one the plan can name (a feature
    run), and by the run alone for a tracks variant. An entry that names no index (an
    attempt that marked it rowed and recorded no index) belongs by its run alone to
    every parent whose run it names, and one that names no run belongs to every
    parent.
    """
    if not dropped:
        return {}
    found: dict[str, tuple[DroppedEntry, ...]] = {}
    for parent in planned.parents:
        step = plan.step(parent)
        wanted: set[tuple[str | None, str]] = set()
        if step.storage_name and step.run_id:
            index = _relative_posix(
                ds.base_dir, feature_index_path(ds, step.storage_name)
            )
            wanted.add((index, step.run_id))
        if step.tracks_variant:
            wanted.add((None, step.tracks_variant))
        items = tuple(
            item
            for item in dropped
            if any(
                item.run_id in ("", run)
                and (index is None or item.index in ("", index))
                for index, run in wanted
            )
        )
        if items:
            found[parent] = items
    return found


def _failed_by_parent(
    ds: Dataset,
    plan: Plan,
    planned: PlannedStep,
    dropped: Collection[DroppedEntry],
) -> dict[str, frozenset[Entry]]:
    """The entries of *dropped* that each parent of *planned* wrote its rows for."""
    return {
        parent: frozenset((item.entry[0], item.entry[1]) for item in items)
        for parent, items in _dropped_by_parent(ds, plan, planned, dropped).items()
    }


def parents_dropped_in_scope(
    ds: Dataset, plan: Plan, step_id: str, dropped: Collection[DroppedEntry]
) -> tuple[DroppedEntry, ...]:
    """The entries of *dropped* that *step_id*'s parents lost from its target.

    These are the entries a step that runs anyway records in a ``parents_dropped``
    event. Sorted as *dropped* is not, by index, run and entry.

    Args:
        ds: The dataset.
        plan: The step's graph.
        step_id: The step.
        dropped: The entries that the commits of the parents' batches report.
    """
    planned = plan.step(step_id)
    target = step_target(planned, plan)
    found = {
        item
        for item in _read_entry_by_entry(
            planned, _dropped_by_parent(ds, plan, planned, dropped)
        )
        if (item.entry[0], item.entry[1]) in target
    }
    return tuple(sorted(found, key=dropped_entry_order))


def _relative_posix(base_dir: Path, path: Path) -> str | None:
    """*path* named from *base_dir* as a POSIX path, ``None`` when it lies outside."""
    for root, target in ((base_dir, path), (base_dir.resolve(), path.resolve())):
        try:
            return target.relative_to(root).as_posix()
        except ValueError:
            continue
    return None


def _sampled(entries: Iterable[Entry]) -> str:
    """The first of *entries* in order, as a refusal lists them."""
    return ", ".join(sorted(str(entry) for entry in entries)[:MISSING_SAMPLE])


def _lacking_stack(
    plan: Plan, parents: tuple[str, ...], target: frozenset[Entry]
) -> frozenset[Entry] | None:
    """What the inputs of a stacking step lack of *target*, taken together.

    Each entry is read from one input, so the inputs answer for *target* as a
    union: complete, and planned over every entry of it between them, or else
    the entries of it that none of them holds.
    """
    steps = [plan.step(parent) for parent in parents]
    if all(_answers_for_target(step) for step in steps) and target <= frozenset(
        entry for step in steps for entry in step.coverage.target
    ):
        return None
    outside = target - frozenset(
        entry for step in steps for entry in step.coverage.covered
    )
    return outside or None


def _lacking(
    plan: Plan, step_id: str, target: frozenset[Entry], *, entry_by_entry: bool
) -> frozenset[Entry] | None:
    """What a parent lacks of what its reader is planned over, ``None`` for nothing.

    A complete parent lacks nothing it was planned over. Read entry by entry, it
    must also have been planned over the whole of *target*, which a step scope
    can make wider than the parent's own target; the entries it lacks are then
    those of *target* it does not hold. A parent read otherwise lacks only what
    its own coverage misses. One whose entries are all left out computes none
    and lacks nothing. A parent bound to a run computes nothing, so read
    entry by entry it is complete only where that run holds its target.
    """
    try:
        parent = plan.step(step_id)
    except KeyError:  # pragma: no cover - parents come from the same recipe
        return None
    held = parent.coverage.covered
    complete = parent.status in COMPLETE_STATUSES
    if entry_by_entry:
        if _answers_for_target(parent) and target <= parent.coverage.target:
            return None
        outside = target - held
        return outside or None
    if complete or parent.emptied or not (target - held):
        return None
    return parent.coverage.missing or (target - held)


def _answers_for_target(step: PlannedStep) -> bool:
    """Whether *step* holds every entry it was planned over, read entry by entry.

    A complete step does. A step bound to a run is complete without computing,
    so it does only where the pinned run covers its target.
    """
    if step.status == BOUND_STATUS:
        return step.coverage.covers_all or not step.coverage.missing
    return step.status in COMPLETE_STATUSES


def _refuse_card_device(planned: PlannedStep) -> None:
    """Refuse a leased step whose ``device`` names a card other than its own.

    A step that holds a card sees only that card, so its ``device`` index counts
    within it and ``0`` names it. Another index, or a list, would reach a card the
    step was not leased or fail inside the tool. A wrong card is not a shortfall,
    so no flag answers it.
    """
    card = leased_card()
    device = planned.spec.params.get("device")
    if not card or not names_another_card(device):
        return
    raise StepRefused(
        "gpu_card_not_leased",
        planned.step_id,
        f"step {planned.step_id!r} was leased GPU {card} alone, but its device is "
        f"{device!r}. Under a lease, device 0 names that card. Set device to 0, "
        f"'cuda' or leave it unset.",
        {"card": card, "device": device},
    )


def emptied_parents(plan: Plan, planned: PlannedStep) -> tuple[str, ...]:
    """The steps that *planned* reads and that have every entry left out.

    None for a step that is itself settled without computing, or complete, which
    reads nothing.
    """
    if planned.emptied or planned.is_complete:
        return ()
    return tuple(parent for parent in planned.data_parents if plan.step(parent).emptied)


def emptied_parent_message(step_id: str, parent: str) -> str:
    """Why *step_id* cannot read *parent*, whose entries were all left out."""
    return (
        f"step {parent!r} had every one of its entries left out and computed "
        f"nothing, so step {step_id!r} has nothing of it to read."
    )


def refuse_emptied_parent(plan: Plan, planned: PlannedStep) -> None:
    """Refuse a step that reads a step whose entries were all left out.

    Such a parent names no run, and a reference to no run is read as the latest
    run of its storage. ``allow_partial`` does not answer it.

    Raises:
        StepRefused: ``upstream_empty``.
    """
    for parent in emptied_parents(plan, planned):
        raise StepRefused(
            "upstream_empty",
            planned.step_id,
            emptied_parent_message(planned.step_id, parent),
            {"parent": parent, "target": 0},
        )


def refuse_unresolved_parents(plan: Plan, planned: PlannedStep) -> None:
    """Refuse to run a step while a step that it reads has no run.

    Raises:
        StepRefused: ``parent_unrecorded``.
    """
    for parent in planned.data_parents:
        if plan.step(parent).run_id is None:
            raise StepRefused(
                "parent_unrecorded",
                planned.step_id,
                f"step {parent!r} has no run, so step {planned.step_id!r} cannot "
                f"name what it reads. Run {parent!r} first.",
                {"parent": parent},
            )


def _refuse_empty_upstream(
    plan: Plan, planned: PlannedStep, *, allow_partial: bool
) -> None:
    """Refuse a step above which something ran and wrote nothing.

    A step whose manifest resolves empty finishes cleanly with zero outputs, and
    a consumer would happily chain onto the empty directory. Never-ran and
    ran-and-produced-nothing both read as ``absent``, so the finish is what tells
    them apart, and it is the one wrongness a count *can* see.

    A media variant that covers no entry and holds some cameras of one reads
    ``partial``. It is short rather than empty, so *allow_partial* answers for it.

    Raises:
        StepRefused: ``upstream_empty`` for a parent that holds nothing.
        CoverageShortfall: A parent holds only some cameras, and *allow_partial* is
            not set.
    """
    for parent_id in planned.parents:
        try:
            parent = plan.step(parent_id)
        except KeyError:  # pragma: no cover - parents come from the same recipe
            continue
        if not parent.finished or parent.coverage.covers_all:
            continue
        if parent.coverage.target and not parent.coverage.covered:
            if parent.status == "partial":
                if allow_partial:
                    continue
                target = step_target(planned, plan)
                raise CoverageShortfall(
                    planned.step_id,
                    len(target - parent.coverage.target),
                    len(target),
                    f"parent {parent_id!r} holds some cameras but no whole entry: "
                    f"missing {_sampled(parent.coverage.missing)}",
                    entry_scoped=True,
                )
            raise StepRefused(
                "upstream_empty",
                planned.step_id,
                f"step {parent_id!r} finished having written no entries, so "
                f"step {planned.step_id!r} would read an empty artifact. Check "
                f"what {parent_id!r} was asked to compute before running this.",
                {"parent": parent_id, "target": len(parent.coverage.target)},
            )


def _refuse_variant_disagreement(ds: Dataset, plan: Plan, planned: PlannedStep) -> None:
    """Refuse when an op parent produced a tracks variant other than the pinned one.

    The variant an op step will write is *minted* from the recipe's settings at
    planning time, because a params-only payload is knowable before the op runs.
    That makes it a prediction, and this is where the prediction meets the index
    the op actually wrote. Reading it back is a verification, never the mechanism
    by which the edge resolves -- an index with no rows in it yet would otherwise
    hash an empty term where execution hashes a real one.

    A step that reads several cameras pins no variant of its own, so the ops among
    the steps of its views are asked, and the message names the camera.
    """
    views = views_params("feature", planned.spec.feature, planned.spec.params)
    read = {
        view
        for value in views.values()
        for view in named_views(value).values()
        if isinstance(view, str)
    }
    if planned.spec.tracks_run_id is None and not read:
        return
    from ..tracks_index import tracks_rows, variant_for_producer_run

    for parent_id in planned.data_parents if read else planned.parents:
        try:
            parent = plan.step(parent_id)
        except KeyError:  # pragma: no cover - parents come from the same recipe
            continue
        if parent.kind != "op" or not parent.tracks_variant or not parent.run_id:
            continue
        produced = variant_for_producer_run(tracks_rows(ds), parent.run_id)
        if produced is None or produced == parent.tracks_variant:
            # ``None`` is not a disagreement: the op has written no rows this
            # step can check against, which the coverage check already reports.
            continue
        camera = split_step_id(parent_id)[1] if read else ""
        of_camera = f" for camera {camera!r}" if camera else ""
        raise StepRefused(
            "variant_mismatch",
            planned.step_id,
            f"step {planned.step_id!r} is pinned to tracks variant "
            f"{parent.tracks_variant!r}{of_camera}, but run {parent.run_id!r} of step "
            f"{parent_id!r} produced {produced!r}. Re-plan rather than reading "
            f"tables under a name that does not describe them.",
            {
                "parent": parent_id,
                "pinned": parent.tracks_variant,
                "produced": produced,
                "producer_run_id": parent.run_id,
            },
        )

"""How much a step reads, and which of its entries a plain attempt would compute.

A caller that sizes a step before running it (a queue choosing memory, a script
cutting an array of attempts) asks this instead of planning the recipe itself. The
step is planned as :func:`~.step.execute_step` plans it: against the parents'
recorded runs and the request's exclusions, with nothing refused. Its feature is
built and its manifest resolved over the step's entries, and the rows come from the
input files' footers (:mod:`mosaic.core.pipeline.input_size`), so no table is read
and nothing is written.

**A step that cannot be sized says why.** An op step reads no table. A step below an
op or a feature that has not written what it reads has no manifest yet. Both report
``inputs_ready=False`` with the reason, and the counts of entries stay.

**``run_id`` is a prediction.** It is the plan's identity for the step, or ``None``
where the plan cannot resolve it yet because an op of the recipe has not written
what the step reads. The step plans its identity again when it starts, so for a
``scope_dependent`` step the value moves if entries are quarantined before then, and
a bound or pinned step gives the run it serves.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from mosaic.core.entry import Entry, entry_token
from mosaic.core.scope import Scope

from .._views import reads_no_entries, views_of
from ..definitions.scope import definition_scope
from ..feature_levels import EmitsLevel
from ..input_size import (
    NO_COVARIATES,
    EntryCovariates,
    EntryInputSize,
    by_rows,
    entry_input_size,
    step_tracks_variants,
    tracks_covariates,
)
from ..loading import resolve_sequence_identity, stacks_inputs
from ..manifest import ManifestEntry, UnrunFeatureInput, build_manifest
from ..parent_commits import after_batches_from_environment, await_parent_batches
from ..params_facts import params_equal_defaults, params_identity_digest
from ..resolve import resolve_references
from .cameras import RecordedExpansionUnreadable, request_recipe
from .claims import FileFailureStore
from .model import GraphModel
from .parents import pinned_parents
from .output_check import asked_with_failing, step_failing_entries
from .plan import plan_pipeline, step_target
from .quarantine import narrow_by_quarantine
from .request import load_recipe_for_request
from .resolve import StepBuildError, build_step_feature
from .step_preflight import (
    emptied_parent_message,
    emptied_parents,
    recipe_invalid_refusal,
)

if TYPE_CHECKING:
    from collections.abc import Collection
    from pathlib import Path

    from mosaic.core.dataset import Dataset
    from mosaic.core.pipeline.types.feature import Feature
    from mosaic.core.pipeline.types.inputs import InputsLike
    from mosaic.core.pipeline.types.results import Result
    from mosaic.core.pipeline.types.views import CameraViews

    from .._utils import ResolvedScope
    from ..input_join import InputJoin
    from ..manifest import Manifest
    from .model import Request
    from .plan import Plan, PlannedStep

__all__ = [
    "EntryRowsWire",
    "StepEntryFiles",
    "StepEntrySizes",
    "StepInputSizeWire",
    "step_entry_files",
    "step_entry_sizes",
    "step_feature",
    "step_input_size",
    "unready",
]


class EntryRowsWire(GraphModel):
    """One entry of a step and the rows it reads.

    Attributes:
        group: The entry's group.
        sequence: The entry's sequence.
        token: ``group:sequence`` (a bare sequence in the empty group), the form
            ``--step-entries`` takes.
        rows: The footer rows of the entry's input files. 0 for an entry the
            step's inputs do not hold, or whose footers cannot be read.
        ids_per_frame: Distinct non-null ``(frame, id)`` pairs over the frames
            of the entry's extent, or ``None``.
        pair_frames: Ordered pairs summed over the frames, or ``None``. The
            lower bound that the rows and frames give when ``pair_frames_bound``
            is true.
        pair_frames_bound: Whether ``pair_frames`` is that lower bound, because
            the entry's tracks row records no pair count.
        frames: The length of the entry's frame extent, or ``None``.
        keypoints: The keypoints of the entry's tracks, or ``None``.
        fps: The frame rate that the entry's indexed media measured, or
            ``None``.

    The covariates are the tracks index row's, in the variants the step reads.
    A step whose inputs cannot be resolved yet, and an entry with no row or two
    variants to choose between, leave them ``None`` and ``pair_frames_bound``
    false.
    """

    group: str
    sequence: str
    token: str
    rows: int
    ids_per_frame: float | None = None
    pair_frames: int | None = None
    pair_frames_bound: bool = False
    frames: int | None = None
    keypoints: int | None = None
    fps: float | None = None


class StepInputSizeWire(GraphModel):
    """The input size of one step of one request.

    Attributes:
        request_id: The request.
        step: The step's id in the recipe.
        kind: Whether the step runs a feature or an op.
        inputs_ready: False when the step's inputs cannot be measured yet: an op
            step, a step whose inputs name a run that is not written, or a step
            the plan refuses.
        reason: Why the inputs are not ready, ``""`` otherwise.
        scope_dependent: Whether the step's identity covers its set of entries,
            so an attempt computes all of them or none.
        fits: Whether the step learns from the entries it covers.
        entries: The step's entries.
        entries_to_compute: The entries a plain attempt would compute: the
            uncomputed ones, the drifted ones of a complete-but-drifted or
            partial step, and every entry of a ``scope_dependent`` step. 0 for a
            step that is complete, bound or pinned.
        rows: The footer rows of the step's input files over its entries.
        rows_to_compute: The same over the entries to compute.
        largest_entry_rows: The rows of the step's largest entry.
        columns_max: The most columns any entry's input files hold, summed over
            the files of that entry.
        entries_to_compute_by_rows: Every entry to compute with its rows, largest
            first and ties by ``(group, sequence)``. An entry quarantined and
            excluded by the request is left out, as the plan leaves it out. An
            entry waiting out a backoff is listed, because a backoff narrows one
            attempt only.
        run_id: The run the plan names for the step, or ``None`` while an op of
            the recipe has not written what it reads. A prediction: the step
            plans its identity again when it starts.
        feature_version: The feature's ``version``, or ``None`` for an op step
            and for a step the plan refuses whose feature cannot be built.
            Reported whether or not the step's inputs are ready.
        emits: The level the feature declares its output at, which is
            ``as-input`` for a feature that passes its input's level through.
            ``None`` where ``feature_version`` is.
        params_digest: The params term of the step's run id, 10 hex characters,
            which leaves out the fields that do not enter a run's identity.
            ``None`` where ``feature_version`` is.
        params_default: Whether the step's params equal the feature's defaults,
            by the same dump. False for a feature whose params have a required
            field. ``None`` where ``feature_version`` is.
    """

    request_id: str
    step: str
    kind: Literal["feature", "op"]
    inputs_ready: bool
    reason: str
    scope_dependent: bool
    fits: bool
    entries: int
    entries_to_compute: int
    rows: int
    rows_to_compute: int
    largest_entry_rows: int
    columns_max: int
    entries_to_compute_by_rows: tuple[EntryRowsWire, ...]
    run_id: str | None
    feature_version: str | None
    emits: EmitsLevel | None
    params_digest: str | None
    params_default: bool | None


def step_input_size(ds: Dataset, request: Request, step_id: str) -> StepInputSizeWire:
    """Report what step *step_id* of *request* reads, and its entries to compute.

    Reads only: the plan is made with the request's exclusions as they are, the
    failure store is not written, and no lock is taken.

    A bound or pinned step computes nothing, so it has no entries to compute. A
    complete step computes the entries that fail their feature's own output
    check. For a media feature that check reads a few columns of each covered
    entry's output and stats the files they name. Entries quarantined by
    repeated failures are left out as the step's own attempt leaves them out:
    with ``request.allow_partial`` the step is planned again without them, which
    can change its ``run_id`` and, for a ``scope_dependent`` step, its entries.
    Without it the step would be refused for the shortfall, so ``inputs_ready``
    is False with that reason.

    The plan and the step's feature are made under a ``load=False`` definition
    scope that pins the request's ``definitions``. A ``def:`` step is sized
    against the version the request pinned, from its sidecar, and imports no
    definition, so a ``def:`` step is sized by its parquets alone. A caller's
    disabled scope stays disabled.

    Before it measures, the call waits for the commits of the batches that
    ``MOSAIC_AFTER_BATCHES`` names and verifies the generations they reached, so a
    recount after a round of attempts sees the rows they committed. The wait writes
    nothing and takes no lock.

    Args:
        ds: The dataset, which may be opened read-only.
        request: The submission the step belongs to.
        step_id: The step.

    Returns:
        The step's sizes. ``inputs_ready`` is False, with the reason, for a step
        that cannot be measured yet.

    Raises:
        KeyError: The request has no step *step_id*.
        StepRefused: A parent step's run-log records no run, the steps that the
            request recorded do not read (``recipe_invalid``), or
            ``parent_uncommitted`` for a commit that did not finish or a generation
            that is not visible here.
        FeatureDefinitionsNotAllowed: The definition scope in force is disabled
            and the request names a feature definition.
    """
    _ = await_parent_batches(
        ds, after_batches_from_environment(), step_id=step_id, accounting=False
    )
    with definition_scope(ds, load=False, pins=request.definitions):
        return _step_input_size(ds, request, step_id)


def _step_input_size(ds: Dataset, request: Request, step_id: str) -> StepInputSizeWire:
    """Size step *step_id* of *request* in the definition scope in force."""
    document = load_recipe_for_request(ds.base_dir, request)
    try:
        recipe = request_recipe(document, request)
    except RecordedExpansionUnreadable as unreadable:
        raise recipe_invalid_refusal(step_id, unreadable) from unreadable
    _ = recipe.step(step_id)
    store = FileFailureStore(ds.base_dir)
    excluded = set(store.exclusions(request.request_id).entries)
    recorded = {**pinned_parents(ds, recipe, request, step_id), **request.pins}

    def plan_without(extra: Collection[Entry]) -> Plan:
        return plan_pipeline(
            ds,
            document,
            request=request,
            recorded=recorded,
            quarantined=excluded | set(extra),
            refuse=False,
            ignore_unavailable=True,
        )

    plan = plan_without(())
    planned = plan.step(step_id)
    held_back = ""
    failing = step_failing_entries(ds, request, planned, excluded)
    if planned.unread or (planned.is_complete and not failing):
        # The step's own attempt serves its run, or settles a step that no step
        # which runs reads, and computes nothing.
        asked: tuple[Entry, ...] = ()
    else:
        narrowed = narrow_by_quarantine(
            store,
            plan,
            step_id,
            allow_partial=request.allow_partial,
            replan=plan_without,
            failing=failing,
        )
        plan, planned = narrowed.plan, narrowed.planned
        if narrowed.quarantined and request.allow_partial:
            failing = step_failing_entries(
                ds, request, planned, excluded | narrowed.quarantined
            )
        if planned.is_complete and not failing:
            asked = ()
        elif narrowed.quarantined and not request.allow_partial:
            asked = tuple(
                entry for entry in narrowed.asked if entry not in narrowed.quarantined
            )
            held_back = str(narrowed.shortfall())
        else:
            asked = asked_with_failing(planned, plan, failing)
    target = step_target(planned, plan)

    reason = "" if planned.unread else unready(planned, plan)
    # A step with every entry left out has nothing to measure, so no feature is
    # built for it.
    feature = (
        None
        if planned.emptied
        else step_feature(planned, tolerate_failure=bool(reason))
    )
    measured = StepEntrySizes(sizes={}, resolved=None, reason=reason)
    if feature is not None and not reason and not planned.unread:
        measured = step_entry_sizes(ds, planned, target, feature=feature)
    sizes = measured.sizes
    reason = measured.reason or held_back

    rows_of = {entry: (sizes[entry].rows if entry in sizes else 0) for entry in asked}
    ordered = by_rows(rows_of)
    # A run over views records no covariate of its cameras' tracks.
    views_step = feature is not None and views_of(feature) is not None
    covariates = _covariates(
        ds, planned, None if views_step else measured.resolved, ordered
    )
    return StepInputSizeWire(
        request_id=request.request_id,
        step=step_id,
        kind=planned.kind,
        inputs_ready=not reason,
        reason=reason,
        scope_dependent=planned.scope_dependent,
        fits=planned.fits,
        entries=len(target),
        entries_to_compute=len(asked),
        rows=sum(size.rows for size in sizes.values()),
        rows_to_compute=sum(rows_of.values()),
        largest_entry_rows=max((size.rows for size in sizes.values()), default=0),
        columns_max=max((size.columns for size in sizes.values()), default=0),
        entries_to_compute_by_rows=tuple(
            EntryRowsWire(
                group=group,
                sequence=sequence,
                token=entry_token(group, sequence),
                rows=rows_of[(group, sequence)],
                **dataclasses.asdict(covariates[(group, sequence)]),
            )
            for group, sequence in ordered
        ),
        run_id=planned.run_id,
        feature_version=None if feature is None else feature.version,
        emits=None if feature is None else feature.emits,
        params_digest=None
        if feature is None
        else params_identity_digest(feature.params),
        params_default=None
        if feature is None
        else params_equal_defaults(feature.params),
    )


def step_feature(planned: PlannedStep, *, tolerate_failure: bool) -> Feature | None:
    """Return the feature a feature step runs, or ``None`` for an op step.

    Args:
        planned: The step.
        tolerate_failure: Whether a step the plan refuses reads as ``None`` when
            its feature cannot be built, instead of raising.

    Raises:
        StepBuildError: The feature cannot be built, and *tolerate_failure* is
            false.
    """
    if planned.kind == "op":
        return None
    try:
        return build_step_feature(planned.spec)
    except StepBuildError:
        if not tolerate_failure:
            raise
        return None


def _covariates(
    ds: Dataset,
    planned: PlannedStep,
    resolved: ResolvedScope | None,
    entries: list[Entry],
) -> dict[Entry, EntryCovariates]:
    """Return the covariates of *entries*, none where *resolved* is ``None``."""
    if resolved is None:
        return {entry: NO_COVARIATES for entry in entries}
    return tracks_covariates(
        ds,
        entries,
        tracks_run_id=planned.spec.tracks_run_id,
        variants=step_tracks_variants(ds, resolved),
    )


def unready(planned: PlannedStep, plan: Plan) -> str:
    """Why *planned* has no inputs to measure before any is read, or ``""``."""
    if planned.kind == "op":
        return f"step {planned.step_id!r} is an op, which reads no input table"
    own = [problem for problem in plan.problems if problem.step == planned.step_id]
    if own:
        return f"the plan refuses step {planned.step_id!r}: {own[0].message}"
    for parent in emptied_parents(plan, planned):
        return emptied_parent_message(planned.step_id, parent)
    return ""


@dataclass(frozen=True, slots=True)
class StepEntrySizes:
    """What a step's input files hold per entry.

    Attributes:
        sizes: Each entry the step's inputs hold, with its size.
        resolved: What the inputs resolved to, or ``None`` wherever *reason* is
            set.
        reason: Why the sizes could not be read, ``""`` when they were.
    """

    sizes: dict[Entry, EntryInputSize]
    resolved: ResolvedScope | None
    reason: str


@dataclass(frozen=True, slots=True)
class StepEntryFiles:
    """The input files of a step per entry, before any of them is read.

    Attributes:
        entries: Each entry the step's inputs hold, with its manifest entry.
        resolved: What the inputs resolved to, or ``None`` wherever *reason* is
            set.
        reason: Why the files are not known, ``""`` when they are.
        missing: The tables that an index names for entries of the target and no
            file holds (``ResolvedScope.tables_missing``). *entries* lacks their
            files.
    """

    entries: dict[Entry, ManifestEntry]
    resolved: ResolvedScope | None
    reason: str
    missing: tuple[Path, ...] = ()


type _Read = str | tuple[str, str | None]
"""What one input or view reads: ``"tracks"`` or a variant, or a run reference."""


@dataclass(frozen=True, slots=True)
class _ManifestKey:
    """Every argument of :meth:`ManifestMemo.build`, as far as a manifest reads it.

    Attributes:
        inputs: Each input in declared order.
        track_input: Whether the inputs are read as track-shaped, which the class
            of the inputs says.
        target: The entries.
        tracks_run_id: The tracks variant of the step.
        stack: Whether the inputs are stacked.
        join: The declared merge.
        views: Each camera and what it reads, ``None`` without views.
    """

    inputs: tuple[_Read, ...]
    track_input: bool
    target: tuple[Entry, ...]
    tracks_run_id: str | None
    stack: bool
    join: InputJoin | None
    views: tuple[tuple[str, _Read], ...] | None


def _read(item: str | Result[str]) -> _Read:
    return item if isinstance(item, str) else (item.feature, item.run_id)


class ManifestMemo:
    """The manifests built over one dataset, one for each set of arguments.

    Steps that read the same files of the same entries share a manifest, which
    nothing may change. A memo lasts for one call that reads many steps: it does
    not see a dataset that changes afterwards. A build that raises is not kept.
    """

    def __init__(self, ds: Dataset) -> None:
        self._ds = ds
        self._built: dict[_ManifestKey, tuple[Manifest, ResolvedScope]] = {}

    def build(
        self,
        inputs: InputsLike,
        target: Collection[Entry],
        *,
        tracks_run_id: str | None,
        stack: bool,
        join: InputJoin | None,
        views: CameraViews | None,
    ) -> tuple[Manifest, ResolvedScope]:
        """Return :func:`~mosaic.core.pipeline.manifest.build_manifest` over *target*.

        *inputs* and *views* are read as pinned, so resolve their references
        before the call.
        """
        entries = sorted(target)
        key = _ManifestKey(
            inputs=tuple(_read(item) for item in inputs.root),
            track_input=getattr(type(inputs), "_track_input", False),
            target=tuple(entries),
            tracks_run_id=tracks_run_id,
            stack=stack,
            join=join,
            views=None
            if views is None
            else tuple((camera, _read(view)) for camera, view in views.ordered()),
        )
        built = self._built.get(key)
        if built is None:
            built = build_manifest(
                self._ds,
                inputs,
                Scope(entries=entries),
                tracks_run_id=tracks_run_id,
                stack=stack,
                join=join,
                views=views,
            )
            self._built[key] = built
        return built


def step_entry_sizes(
    ds: Dataset, planned: PlannedStep, target: Collection[Entry], *, feature: Feature
) -> StepEntrySizes:
    """Return the input size of each entry of *target* that the step's inputs hold.

    Args:
        ds: The dataset, which may be opened read-only.
        planned: The feature step, as its plan resolved it.
        target: The entries to measure.
        feature: The step's feature, built from ``planned.spec``.

    Returns:
        The sizes keyed by entry and what the inputs resolved to, or the reason
        they could not be read.
    """
    found = step_entry_files(ds, planned, target, feature=feature)
    return StepEntrySizes(
        sizes={
            entry: entry_input_size(files) for entry, files in found.entries.items()
        },
        resolved=found.resolved,
        reason=found.reason,
    )


def step_entry_files(
    ds: Dataset,
    planned: PlannedStep,
    target: Collection[Entry],
    *,
    feature: Feature,
    manifests: ManifestMemo | None = None,
) -> StepEntryFiles:
    """Return the input files of each entry of *target* that the step's inputs hold.

    The files are not read for their rows and columns, so a caller can count them
    before it opens one (:func:`~mosaic.core.pipeline.input_size.footer_files`).
    Some footers are read all the same, to learn whether a run writes tracks. A
    feature that declares ``TrackInputs`` and reads a feature result, and a view
    over a run, open one output of that run, and of each track-producing run
    behind a track-shaped one. That output may belong to an entry outside
    *target*.

    Args:
        ds: The dataset, which may be opened read-only.
        planned: The feature step, as its plan resolved it.
        target: The entries to find.
        manifests: The manifests of the call over *ds*, for a caller that reads
            many steps. Without one the step's manifest is built here.
        feature: The step's feature, built from ``planned.spec``. It is changed
            in place (:func:`~mosaic.core.pipeline.resolve.resolve_references`):
            each unpinned reference in its params, in ``feature.inputs`` and in
            its views over runs is pinned, and a feature that declares
            ``pin_from_dataset`` sets its params fields that name dataset state.
            Nothing is pinned for a step that reads no inputs or an empty
            *target*.

    Returns:
        The manifest entries keyed by entry and what the inputs resolved to, or
        the reason they are not known.
    """
    if reads_no_entries(feature):
        return _unfound(f"step {planned.step_id!r} reads no inputs")
    if not target:
        return _unfound(f"step {planned.step_id!r} covers no entries yet")
    # The inputs alone are read here, so no model is asked for. The fit that a
    # params reference names need not have run.
    _ = resolve_references(
        ds, feature, unchecked_models=type(feature.params).model_fields
    )
    views = views_of(feature)
    memo = ManifestMemo(ds) if manifests is None else manifests
    try:
        manifest, resolved = memo.build(
            feature.inputs,
            target,
            tracks_run_id=planned.spec.tracks_run_id,
            stack=stacks_inputs(feature),
            join=planned.spec.join,
            views=views,
        )
    except UnrunFeatureInput as exc:
        return _unfound(f"an input of step {planned.step_id!r} is not written: {exc}")
    except ValueError as exc:
        # The views are refused, and the attempt of the step refuses with this.
        if views is None:
            raise
        return _unfound(str(exc))
    if not manifest:
        return _unfound(
            f"the inputs of step {planned.step_id!r} hold none of its entries",
            missing=resolved.tables_missing,
        )
    entry_map = resolved.entry_map
    return StepEntryFiles(
        entries={
            resolve_sequence_identity(key, entry_map): files
            for key, files in manifest.items()
        },
        resolved=resolved,
        reason="",
        missing=resolved.tables_missing,
    )


def _unfound(reason: str, *, missing: tuple[Path, ...] = ()) -> StepEntryFiles:
    """Return the files of a step whose inputs are not known, for *reason*."""
    return StepEntryFiles(entries={}, resolved=None, reason=reason, missing=missing)

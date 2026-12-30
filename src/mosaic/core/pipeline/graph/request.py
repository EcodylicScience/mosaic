"""Turning a recipe into a submission: two files, and one attempt id per step.

A recipe says what the pipeline is; a request says what one person asked for, of
one dataset, on one occasion. Submitting writes both into the dataset -- the
recipe addressed by its digest, the request by its own id -- and assigns every
step its execution id **before anything runs**, which is what makes the request
document complete at submit rather than filled in as work lands.

**The execution-id map is the load-bearing part.** A step that re-resolved its
input by *feature name* at its own start would fall through to the latest-run
rule, which is wall clock: two requests on one dataset running one feature with
different params would cross-bind, the second step of one picking up the other's
output because its index row landed a second later. Naming the parent's attempt
removes the ambiguity, because a step then reads *its own parent's* run-log for
the identity to pin.

**Nothing here submits anything.** It resolves, writes two files and returns the
plan. What consumes the plan differs -- a shell loop, a job array, a queue, or
the sequential runner in this process -- and that difference is a calling policy
rather than an architecture.
"""

from __future__ import annotations

from contextlib import suppress
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, ClassVar

from mosaic.runlog import new_execution_id, now_iso
from mosaic.core._scope_names import refuse_unknown_names
from mosaic.core.scope import Scope, empty_selector_refusal

from ..convert_ops import ConvertLabelsOp, ConvertTracksOp
from ..definitions.scope import definition_scope
from ..definitions.store import is_definition_slug, parse_definition_slug
from ..error_kind import ClassifiedError, ErrorKind
from ..inventory.scan import tracked_entries
from ..ops import ScopeRefused
from ..parallelism import ParallelSettings, parallel_flags
from ..tag_reads import resolve_tag_ref
from ..tracks_index import tracks_rows, unpinned_read
from .digest import document_digest, recipe_digest
from .cleanup import plan_cleanup
from .model import (
    BoundRef,
    CleanupPolicy,
    CleanupSpec,
    CleanupTarget,
    ComputedRun,
    FeatureStepSpec,
    OpStepSpec,
    Recipe,
    Request,
    refuse_pins_beside_apply,
)
from .plan import (
    Plan,
    covered_entries,
    expansion_awaited,
    plan_pipeline,
    takes_no_entries,
)
from .serialize import plan_fingerprint, plan_matches_fingerprint
from ..refusal import StepRefused
from .resolve import declaration_catalog, declared_version
from .recipe_store import read_recipe_document, recipe_path
from .retirement import validate_retirement
from .scope import media_universe
from .step_ids import split_step_id
from .store import (
    OpenDuplicate,
    check_request_id,
    open_duplicates,
    open_requests_sentence,
    requests_sharing,
    save_computes,
    save_recipe,
    save_request,
    submission_lock,
)
from .validate import check_recipe, reject_unless_valid

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence
    from pathlib import Path

    from mosaic.core.dataset import Dataset
    from mosaic.core.entry import Entry
    from mosaic.core.json_value import JsonValue

    from ..inventory.cache import InventoryCache
    from ..label_series import LabelRevisionRef
    from .apply import AppliedFit
    from .compatibility import DeclarationCatalog
    from .status import RequestSummaryWire

__all__ = [
    "request_unknown_camera",
    "CleanupNeedsPlan",
    "CleanupOnManagedDataset",
    "DuplicateRequest",
    "PlanChanged",
    "ReviewedPlan",
    "SubmittedRequest",
    "computed_runs",
    "load_recipe_for_request",
    "plan_open_requests",
    "planning_request",
    "step_argv",
    "submit_request",
]


@dataclass(frozen=True, slots=True)
class SubmittedRequest:
    """One submission: the request document, where it landed, and its plan.

    Attributes:
        request: What was asked for, with every step's attempt id assigned.
        plan: What the recipe resolves to against this dataset, right now,
            with the submission's binds. A preview: every step resolves its own
            identity again at its own start, so nothing downstream may treat
            these identifiers as authoritative.
        recipe_path: Where the recipe was copied to inside the dataset.
        request_path: Where the request document was written.
        duplicates: The requests open at submit that compute a run this one
            computes (:func:`~.store.open_duplicates`), in descending id order.
    """

    request: Request
    plan: Plan
    recipe_path: Path
    request_path: Path
    duplicates: tuple[OpenDuplicate, ...] = ()


@dataclass(frozen=True, slots=True)
class ReviewedPlan:
    """A plan, with the generation of the inventory it was resolved against.

    Attributes:
        plan: The plan, resolved with the choices the submission it is handed to
            makes (its scope, step scopes, binds, variant, pins and cleanup).
        generation: The :attr:`~..inventory.cache.InventoryCache.generation` of the
            inventory the plan read, taken after it was resolved.
    """

    plan: Plan
    generation: int


class PlanChanged(ClassifiedError):
    """Refuse a submission whose plan has changed since its caller reviewed it.

    Attributes:
        expected: The fingerprint that the submission was given.
        found: The fingerprint of the plan resolved at submit.
    """

    error_kind: ClassVar[ErrorKind] = "conflict"

    def __init__(self, *, expected: str, found: str) -> None:
        message = (
            f"the plan of this recipe has fingerprint {found!r}, and the "
            f"submission expected {expected!r}. The dataset changed after it was "
            f"planned, a run it reused was removed, or the plan was made with "
            f"other entries or binds than the submission's. Plan the recipe "
            f"again with them, review it, and submit with the new fingerprint."
        )
        super().__init__(message)
        self.expected: str = expected
        self.found: str = found

    def error_detail(self) -> dict[str, JsonValue]:
        """Return the expected and the found fingerprints."""
        return {"expected": self.expected, "found": self.found}


class DuplicateRequest(ClassifiedError):
    """Refuse a submission while an open request computes a run it computes.

    Attributes:
        recipe_digest: The recipe of the submission.
        duplicates: The open requests (:func:`~.store.open_duplicates`).
    """

    error_kind: ClassVar[ErrorKind] = "conflict"

    def __init__(
        self, *, recipe_digest: str, duplicates: tuple[OpenDuplicate, ...]
    ) -> None:
        message = (
            f"{open_requests_sentence(duplicates)}, which would compute them again "
            f"at once. Run the open request with 'mosaic pipeline run --request "
            f"<id>', or delete its file under .mosaic/pipelines/requests/ if it "
            f"will not run, then submit again."
        )
        super().__init__(message)
        self.recipe_digest: str = recipe_digest
        self.duplicates: tuple[OpenDuplicate, ...] = duplicates

    def error_detail(self) -> dict[str, JsonValue]:
        """Return the recipe digest, and each open request with its shared steps."""
        return {
            "recipe_digest": self.recipe_digest,
            "duplicates": [duplicate.as_json() for duplicate in self.duplicates],
        }


class CleanupNeedsPlan(ClassifiedError):
    """Refuse a cleanup submitted without the fingerprint of a reviewed plan.

    A cleanup removes the runs that the reviewed plan found removable, so a
    submission asking for one names that plan.
    """

    error_kind: ClassVar[ErrorKind] = "invalid"

    def __init__(self) -> None:
        super().__init__(
            "a cleanup removes the superseded runs of a reviewed plan, so it "
            "needs that plan's fingerprint: plan the recipe with the cleanup, "
            "review it, and submit with its fingerprint (--expect-plan, or "
            "plan_fingerprint on the MCP server)"
        )

    def error_reason(self) -> str:
        """Return ``cleanup_needs_plan``."""
        return "cleanup_needs_plan"


class CleanupOnManagedDataset(ClassifiedError):
    """Refuse a cleanup on a dataset that a service manages.

    The service removes what it manages, and a request file carrying a cleanup
    is one that an older mosaic, such as a service's worker, cannot read.

    Attributes:
        managed_by: The service the manifest names.
    """

    error_kind: ClassVar[ErrorKind] = "unavailable"

    def __init__(self, managed_by: JsonValue) -> None:
        super().__init__(
            f"the dataset is managed by {managed_by!r}, which removes its own "
            f"runs; submit without a cleanup"
        )
        self.managed_by: JsonValue = managed_by

    def error_reason(self) -> str:
        """Return ``cleanup_on_managed_dataset``."""
        return "cleanup_on_managed_dataset"

    def error_detail(self) -> dict[str, JsonValue]:
        """Return the managing service."""
        return {"managed_by": self.managed_by}


def planning_request(
    recipe: Recipe,
    *,
    scope: Scope | None = None,
    bind: Mapping[str, BoundRef] | None = None,
    step_scopes: Mapping[str, Scope] | None = None,
    tracks_run_id: str | None = None,
    labels_run_ids: Mapping[str, str] | None = None,
    tag_revision: LabelRevisionRef | None = None,
    scoring_revisions: Mapping[str, int] | None = None,
    pins: Mapping[str, str] | None = None,
    refit: Iterable[str] = (),
    applied: AppliedFit | None = None,
) -> Request:
    """The request that a submission of *recipe* plans with, before it has ids.

    It carries the choices that every step of the submitted request plans
    with, so a plan made from it, its fingerprint and its tracks checks are the
    ones each step makes. Its ``request_id`` is empty and it assigns no
    execution id. Given *applied*, it records the request applied, and the
    pins, the tracks variant and the locked steps derived from it, in place of
    *pins* and *tracks_run_id*. *refit* is recorded sorted, each step once.
    *labels_run_ids* is recorded as given.
    *tag_revision* is recorded as given. A caller passes the reference that
    :func:`~mosaic.core.pipeline.tag_reads.resolve_tag_ref` resolved.
    *scoring_revisions* is recorded as given.

    Raises:
        ScopeRefused: *scope* holds an empty list, which selects nothing.
        ValueError: A choice the request refuses, such as a step both bound
            and pinned, or a *tag_revision* that names another key than
            ``dataset``.
    """
    refusal = "" if scope is None else empty_selector_refusal(scope)
    if refusal:
        raise ScopeRefused(refusal)
    if applied is not None:
        pins, tracks_run_id = applied.pins, applied.tracks_run_id
    return Request(
        request_id="",
        recipe_digest=recipe_digest(recipe),
        scope=scope if scope is not None else Scope(),
        bind=dict(bind or {}),
        step_scopes=dict(step_scopes or {}),
        tracks_run_id=tracks_run_id,
        labels_run_ids=dict(labels_run_ids or {}),
        tag_revision=tag_revision,
        scoring_revisions=dict(scoring_revisions or {}),
        pins=dict(pins or {}),
        refit=sorted(set(refit)),
        applies_request_id=None if applied is None else applied.request_id,
        locked=[] if applied is None else list(applied.locked),
    )


def submit_request(
    ds: Dataset,
    recipe: Recipe,
    *,
    scope: Scope | None = None,
    bind: Mapping[str, BoundRef] | None = None,
    allow_partial: bool = False,
    max_concurrent_steps: int | None = None,
    owner: str = "",
    request_id: str = "",
    inventory: InventoryCache | None = None,
    catalog: DeclarationCatalog | None = None,
    expect_plan: str | None = None,
    refuse_duplicates: bool = False,
    step_scopes: Mapping[str, Scope] | None = None,
    selections: Mapping[str, str] | None = None,
    cleanup: CleanupPolicy | None = None,
    retire: Iterable[str] = (),
    tracks_run_id: str | None = None,
    labels_run_ids: Mapping[str, str] | None = None,
    tag_revision: LabelRevisionRef | None = None,
    scoring_revisions: Mapping[str, int] | None = None,
    pins: Mapping[str, str] | None = None,
    refit: Iterable[str] = (),
    applies_request_id: str | None = None,
    revalidate: bool = True,
    reviewed: ReviewedPlan | None = None,
) -> SubmittedRequest:
    """Record one submission of *recipe* against *ds*, and resolve its plan.

    Writes the recipe into the dataset and a request document beside it, assigns
    one execution id per planned step, and pins the version every step's producer
    declares. Nothing is executed and nothing is enqueued. A step that the plan
    expands per camera is recorded under its planned ids, with the entries of each,
    so a camera indexed later changes none of them.

    It plans in the definition scope of *ds*, nested in its caller's, and loads
    no definition. The request records in ``definitions`` the full digest that
    each bare ``def:<name>`` step of the recorded plan names, and the
    ``step_versions`` of ``def:`` steps are the sidecars' ``version`` of the
    versions the plan names.

    Args:
        ds: The dataset this submission is against.
        recipe: The graph. Refused before the dataset is touched if malformed.
        scope: Narrow the graph to what this selector names, or ``None`` for
            the dataset's own scope.
        bind: Out-of-graph artifacts this submission pins, by step id.
        allow_partial: Whether a coverage shortfall may proceed.
        max_concurrent_steps: How many of this request's steps may run at once.
            Recorded for whatever schedules the work; nothing here enforces it.
        owner: Free-form attribution recorded on the request.
        request_id: Reuse an externally minted ULID. Empty mints one.
        inventory: A held inventory to plan against.
        catalog: The declarations to resolve against.
        expect_plan: The :func:`~.serialize.plan_fingerprint` of the plan that
            the caller reviewed, planned with the same *scope*, *step_scopes*,
            *bind* and *cleanup*, or ``None`` to submit whatever the plan is now.
        refuse_duplicates: Whether an open request that computes a run of the
            plan, of any recipe (:func:`~.store.open_duplicates`), refuses the
            submission. Otherwise the submission proceeds and reports the open
            requests in ``duplicates``. The check compares the runs of the plan,
            so it runs after planning, under :func:`~.store.submission_lock`
            with the write of the request, and two submissions on one mount
            cannot both pass it. A submitted request whose steps never run stays
            open.
        step_scopes: Narrow single steps, keyed by step id, each intersected
            with *scope*. Recorded on the request, which every step re-plans
            from, less each key that names only bound and pinned steps with one
            of them pinned. The request records them with the scopes that the
            plan resolved from the recipe's names, and no later plan of it looks
            a name up.
        selections: The saved selection each of *scope* (key ``""``) and
            *step_scopes* (a step id) was resolved from, recorded on the request
            for display. *scope* and *step_scopes* hold the resolved entries, and
            neither the plan nor its fingerprint reads the names. A request that
            records one is a file an older mosaic refuses.
        cleanup: Remove the plan's superseded runs after every step has
            finished, judged under this policy, or ``None`` for no cleanup.
            The plan is resolved with them, as :func:`~.cleanup.plan_with_cleanup`
            resolves it, so *expect_plan* must be the fingerprint of a plan reviewed with
            the same policy. The request records the runs that plan found
            removable, less any run *bind* pins, and removes no other.
        retire: The digests of saved recipes to retire, which needs *cleanup*:
            the runs their requests wrote are judged wherever they sit
            (:func:`~.retirement.validate_retirement`). *expect_plan* must be the
            fingerprint of a plan reviewed with the same recipes. The request
            records them in ``cleanup.retired``, for this submission alone.
        tracks_run_id: The tracks variant that each feature step reading the
            tracks without a ``tracks`` reference reads, recorded on the
            request. ``None`` leaves each entry's one variant.
        labels_run_ids: The labels variant that each feature step reading a label
            kind reads, keyed by kind, recorded on the request. A kind left out
            leaves each entry's one variant, and a step reading it refuses an
            entry of two. A step whose labels reference names a conversion step
            keeps that step's variant.
        tag_revision: The revision of the tag table that each step reading it
            reads, naming the key ``dataset``. It is resolved once, before
            anything is planned, whether or not a step reads the table, and the
            request records the revision it names. Without a revision it means
            the latest indexed one. ``None`` leaves the choice to the plan, which
            reads the latest revision when a step reads the table, and the
            request then records that revision. When no step reads the table
            the request records none. A reference that names no origin while
            several datasets' revisions match is planned as it stands, so the
            plan refuses each step reading the table.
        scoring_revisions: The revision of each scoring that a step reading it
            without a ``revision`` reads, by the scoring's key. The request
            records them, and for each other key that a step reads without a
            ``revision`` the revision its plan read, so a step executed from the
            request reads the revision recorded whichever one is indexed later. A
            key read from a payload that is not written has no revision and is
            not recorded.
        pins: The finished run each pinned step serves, keyed by step id,
            recorded on the request. A pinned step is not executed, and the
            steps below it derive their identity from its run.
        refit: The steps to fit again under their run ids, recorded on the
            request. Each attempt of a named step fits it once and loads that
            fit on a retry (:func:`~.step.execute_step`). A name that is not a
            feature step that fits, or that names a bound or pinned step, is a
            problem of the plan (:func:`~.plan.plan_pipeline`).
        applies_request_id: The finished request whose fit this submission
            applies (:func:`~.apply.derive_applied_fit`). The request records
            it, and the pins, the tracks variant and the locked steps derived
            from it, so its steps derive nothing.
        revalidate: Whether *inventory* is revalidated before the plan reads
            it (:func:`~.plan.plan_pipeline`).
        reviewed: A plan the caller resolved with this submission's choices, and
            the generation of *inventory* it read. The submission records it,
            cleanup included, instead of resolving it again, as long as
            *inventory* is still at that generation once it is revalidated: no
            index has moved since. Otherwise the plan is resolved again.

    Returns:
        The request, the plan, the paths of both documents, and the open
        requests that compute a run of the plan.

    Raises:
        RequestIdMalformed: *request_id* is given and is not a ULID. Nothing
            is written.
        FeatureDefinitionsNotAllowed: The definition scope in force is disabled
            and a step names a feature definition. Raised before the recipe is
            validated.
        RecipeInvalid: The recipe is malformed.
        DefinitionDigestAmbiguous: A ``def:`` step names a digest prefix that more
            than one version of its definition starts with.
        PlanChanged: *expect_plan* does not match the plan resolved here
            (:func:`~.serialize.plan_matches_fingerprint`): the plan's own work
            changed, or a step that the reviewed plan reused is no longer
            complete. The dataset is left unwritten.
        DuplicateRequest: *refuse_duplicates* is set and an open request
            computes a run of the plan. Neither the recipe nor the request is
            written.
        StepRefused: The tracks tables the recipe reads are of incompatible
            schemas, or a step reads the tracks with no variant named while an
            entry holds two
            (:func:`~.step_preflight.refuse_mixed_schemas`), or an executed step
            reads the labels of a kind with no variant named while an entry holds
            two (:func:`~.plan.plan_pipeline`, through
            :func:`~.step_preflight.labels_variant_refusal`),
            or a pin is unusable (:func:`~.pins.refuse_unusable_pins`), or
            the request that *applies_request_id* names cannot be applied.
        ValueError: A step is both bound and pinned, a pin names no run,
            *pins* and *applies_request_id* are both given, or *tag_revision*
            names another key than ``dataset``.
        IdentityDeferred: *tag_revision* names a revision that is not indexed.
        LabelSeriesTamperedError: The revision *tag_revision* names, or a revision
            that a step reads of a scoring, changed after it was indexed.
        UnknownScopeNames: *scope* names a group or a sequence that the dataset
            lacks, and the plan is over no entry, in a recipe without a
            conversion step. Raised before anything is written.
        CleanupNeedsPlan: *cleanup* is given without *expect_plan*.
        CleanupOnManagedDataset: *cleanup* is given and a service manages the
            dataset.
        RetireNeedsCleanup: *retire* is given without *cleanup*.
        RetireUnknownRecipe: A digest is not that of a saved recipe that reads.
        RetireOwnRecipe: A digest is *recipe*'s own.
        RetireOpenRecipe: A retired recipe has a request that has not ended.
    """
    if request_id:
        _ = check_request_id(request_id)
    if cleanup is not None:
        if expect_plan is None:
            raise CleanupNeedsPlan()
        if ds.manifest.is_managed:
            raise CleanupOnManagedDataset(ds.manifest.managed_by)
    with definition_scope(ds, load=False):
        applied = None
        if applies_request_id is not None:
            # Imported here, because apply imports this module.
            from .apply import derive_applied_fit

            refuse_pins_beside_apply(pins, applies_request_id)
            catalog = declaration_catalog() if catalog is None else catalog
            # Validated first, as plan_pipeline validates. A malformed recipe is
            # refused as one before the named request is read.
            reject_unless_valid(recipe, catalog)
            applied = derive_applied_fit(
                ds,
                recipe,
                applies_request_id,
                tracks_run_id=tracks_run_id,
                catalog=catalog,
            )
        # Resolved once, before the plan, so that the revision the request records
        # is the one every run id is built from, whichever revision is written
        # while the submission is made.
        pinned_tags = None
        if tag_revision is not None:
            # A reference that matches several datasets' revisions and names no
            # origin stays unresolved. The plan reports it as a problem of each
            # step reading the table, and it is not recorded.
            with suppress(KeyError):
                pinned_tags = resolve_tag_ref(ds, tag_revision, kind="tag_revision")
        planning = planning_request(
            recipe,
            scope=scope,
            bind=bind,
            step_scopes=step_scopes,
            tracks_run_id=tracks_run_id,
            labels_run_ids=labels_run_ids,
            tag_revision=pinned_tags or tag_revision,
            scoring_revisions=scoring_revisions,
            pins=pins,
            refit=refit,
            applied=applied,
        )
        narrowing = planning.scope
        digest = planning.recipe_digest
        retired = validate_retirement(
            ds.base_dir, digest, retire, cleanup=cleanup is not None
        )
        if cleanup is not None:
            from ..inventory.cache import InventoryCache

            inventory = InventoryCache(ds) if inventory is None else inventory
            catalog = declaration_catalog() if catalog is None else catalog
        plan = _unchanged_plan(reviewed, inventory, revalidate=revalidate)
        if plan is None:
            # Planned with the choices that each step plans with. The bound steps,
            # the variant and the pins are judged here as they are at each step.
            plan = plan_pipeline(
                ds,
                recipe,
                request=planning,
                inventory=inventory,
                catalog=catalog,
                revalidate=revalidate,
            )
            if cleanup is not None and inventory is not None and catalog is not None:
                # What plan_with_cleanup does, with the plan_pipeline of this module.
                found_runs = plan_cleanup(
                    ds,
                    plan,
                    policy=cleanup,
                    inventory=inventory,
                    catalog=catalog,
                    recipe_name=recipe.name,
                    own_request=planning,
                    retire=retired,
                )
                plan = replace(plan, cleanup=found_runs)
        _refuse_unheld_scope(ds, recipe, narrowing, plan)
        _refuse_nothing_to_track(ds, recipe, narrowing, plan)
        found = plan_fingerprint(plan)
        if expect_plan is not None and not plan_matches_fingerprint(plan, expect_plan):
            raise PlanChanged(expected=expect_plan, found=found)
        removal = (
            None
            if cleanup is None or plan.cleanup is None
            else CleanupSpec(
                policy=cleanup,
                execution_id=new_execution_id(),
                # The plan keeps the runs that the submission binds.
                approved=[
                    CleanupTarget(storage=run.storage, run_id=run.run_id)
                    for run in plan.cleanup.removable
                ],
                fingerprint=found,
                retired=list(retired),
            )
        )
        definitions = _planned_definitions(recipe, plan)
        # A planned feature step names the version it hashed. Each step reads its
        # own version's ``version``, whatever ``current`` names now.
        versions = {
            planned.step_id: declared_version(
                planned.kind,
                planned.spec.feature if planned.kind == "feature" else planned.runs,
            )
            for planned in plan.steps
        }
        request = planning.model_copy(
            update={
                "request_id": request_id or new_execution_id(),
                "owner": owner,
                "created_at": now_iso(),
                "allow_partial": allow_partial,
                "max_concurrent_steps": max_concurrent_steps,
                "step_executions": {
                    planned.step_id: new_execution_id() for planned in plan.steps
                },
                "step_versions": versions,
                "camera_targets": _camera_targets(plan),
                # An apply can take the fit of a camera that no entry here has.
                "pins": {
                    step_id: run_id
                    for step_id, run_id in planning.pins.items()
                    if step_id in plan.pinned
                },
                # The plan leaves out the scope of pinned steps, which take none.
                "step_scopes": dict(plan.step_scopes),
                "selections": {
                    key: name
                    for key, name in (selections or {}).items()
                    if not key or key in plan.step_scopes
                },
                "definitions": definitions,
                "cleanup": removal,
                "tag_revision": pinned_tags or plan.tags_read,
                "scoring_revisions": {
                    **plan.scorings_read,
                    **planning.scoring_revisions,
                },
            }
        )
        if plan.video_tracking_steps:
            entries = plan.scope.union(*plan.conversion_lost.values())
            request = request.model_copy(update={"submitted_entries": sorted(entries)})
        computes = computed_runs(plan)
        with submission_lock(ds.base_dir):
            duplicates = open_duplicates(
                ds.base_dir,
                digest,
                narrowing,
                computes,
                # The plan's, which hold the scopes resolved from the recipe.
                step_scopes=plan.step_scopes,
            )
            if duplicates and refuse_duplicates:
                raise DuplicateRequest(recipe_digest=digest, duplicates=duplicates)
            recorded = save_recipe(ds.base_dir, recipe)
            # Written before the request file. A request this mosaic wrote is then
            # always read with its runs.
            _ = save_computes(ds.base_dir, request.request_id, computes)
            return SubmittedRequest(
                request=request,
                plan=plan,
                recipe_path=recorded,
                request_path=save_request(ds.base_dir, request),
                duplicates=duplicates,
            )


def _refuse_unheld_scope(
    ds: Dataset, recipe: Recipe, scope: Scope | None, plan: Plan
) -> None:
    """Refuse a request scope that names what the dataset lacks and selects nothing.

    A plan over no entry hands each step an unset scope, which would cover every
    entry. The names are checked as the command line and MCP check them
    (:func:`~mosaic.core._scope_names.refuse_unknown_names`). A submission is
    checked and a plan is not: a plan may name a group that has yet to be added.
    A recipe with a conversion step is not checked, since its raw files can add
    entries, and a ``convert-tracks`` step reports a scope that selects none of
    its rows.

    Raises:
        UnknownScopeNames: *scope* names what the dataset lacks, and *plan* is
            over no entry.
    """
    if scope is None or scope.is_unset or plan.scope:
        return
    conversions = (ConvertTracksOp.kind, ConvertLabelsOp.kind)
    if any(
        isinstance(step, OpStepSpec) and step.kind in conversions
        for step in recipe.steps
    ):
        return
    refuse_unknown_names(ds, scope)


def _refuse_nothing_to_track(
    ds: Dataset, recipe: Recipe, scope: Scope | None, plan: Plan
) -> None:
    """Refuse a recipe that tracks videos over a plan of no entry.

    Every step of it would run over nothing. A recipe with a ``convert-tracks``
    step is not refused: its raw files can add entries, and the step reports a
    scope that selects none of them.

    Raises:
        StepRefused: ``coverage_shortfall``, naming the first step that tracks.
    """
    if not plan.video_tracking_steps or covered_entries(plan):
        return
    if any(
        isinstance(step, OpStepSpec) and step.kind == ConvertTracksOp.kind
        for step in recipe.steps
    ):
        return
    if not (media_universe(ds) or tracked_entries(ds)):
        found = "the dataset has no indexed media"
    elif scope is not None and not scope.is_unset:
        found = "the scope matches no entry of the dataset that has tracks or a video"
    else:
        found = "no entry of the dataset has the tracks that the recipe reads"
    step_id = plan.video_tracking_steps[0]
    raise StepRefused(
        "coverage_shortfall",
        step_id,
        f"step {step_id!r} has no entry to track: {found}. Nothing was submitted.",
    )


def _camera_targets(plan: Plan) -> dict[str, list[Entry]]:
    """The entries that a request records per planned id, before any step scope.

    An entry that the request itself has yet to convert is recorded with the id that
    its cameras give it. Without it the id would read as one that nothing was asked
    of, and the entry's conversion would add no work.
    """
    return {
        step_id: sorted(entries | expansion_awaited(plan, step_id))
        for step_id, entries in plan.camera_targets.items()
    }


def _planned_definitions(recipe: Recipe, plan: Plan) -> dict[str, str]:
    """The full digest that each bare ``def:<name>`` step of *recipe* planned, by name.

    Read off each planned step's spec, whose ``def:`` feature names the version
    the plan resolved. A request pins the versions of the plan it records. A step
    naming a digest resolves to it without a pin, and a pin of its version moves a
    bare step of the same name off the version it was planned at.
    """
    pinned: dict[str, str] = {}
    for planned in plan.steps:
        step = recipe.step(split_step_id(planned.step_id)[0])
        if not isinstance(step, FeatureStepSpec) or not is_definition_slug(
            step.feature
        ):
            continue
        if parse_definition_slug(step.feature)[1] is not None:
            continue
        name, digest = parse_definition_slug(planned.spec.feature)
        if digest is not None:
            pinned[name] = digest
    return pinned


def _unchanged_plan(
    reviewed: ReviewedPlan | None,
    inventory: InventoryCache | None,
    *,
    revalidate: bool,
) -> Plan | None:
    """The reviewed plan if no index has moved since it was resolved, else ``None``."""
    if reviewed is None or inventory is None:
        return None
    if revalidate:
        _ = inventory.revalidate()
    return reviewed.plan if inventory.generation == reviewed.generation else None


def computed_runs(plan: Plan) -> list[ComputedRun]:
    """The runs that submitting *plan* leaves to compute, as a request records them.

    *plan* is planned with the submission's binds: a bound step is the run it
    pins, computes nothing (its status is ``bound``, which is complete), and
    names the runs below it. A step that is complete (``PlannedStep.is_complete``)
    or of no resolved ``run_id`` computes none here, and neither does an unread
    step (``PlannedStep.unread``). A feature step with drift work computes its
    run. A step below it shows drift only once that run records new cells and is
    not listed. The GPU lease gives it a card through its
    ancestor's run. A feature that fits or names its run by its entries, and an
    op that takes no scope, computes its run whole (``ComputedRun.whole``). A
    ``convert-tracks`` step that the request's scope or its step scope narrows
    does not (:func:`~.plan.takes_no_entries`), so two requests converting
    disjoint entries into one variant are not duplicates.

    A complete step whose entries fail their feature's own output check also
    computes, but it is not listed: finding those entries reads each entry's
    output, and a submission does no such read. For the same reason two requests
    that render the same lost entry again are not recorded as duplicates, and
    the entry claim serializes the work.
    """
    return [
        ComputedRun(
            step=planned.step_id,
            storage=planned.storage_name,
            run_id=planned.run_id,
            whole=planned.fits or planned.scope_dependent or takes_no_entries(planned),
        )
        for planned in plan.steps
        if planned.run_id is not None and not planned.is_complete and not planned.unread
    ]


def plan_open_requests(
    base_dir: Path | str, plan: Plan, scope: Scope
) -> tuple[RequestSummaryWire, ...]:
    """Summarize the open requests that a submission of *plan* would meet.

    The running requests of any recipe that compute a run of *plan*, by the rule
    that :func:`~.store.open_duplicates` applies at submit, and the orphaned
    requests of the plan's recipe over an overlapping scope. Each item keeps its
    ``recipe_digest`` and ``verdict``, which tell an orphan that the recipe can
    resume from another recipe's running request.

    Args:
        base_dir: The dataset root.
        plan: The plan, made with the submission's binds and step scopes.
        scope: The scope to be submitted.

    Returns:
        One summary per request, in descending id order.
    """
    return requests_sharing(
        base_dir,
        plan.recipe_digest,
        scope,
        computed_runs(plan),
        step_scopes=plan.step_scopes,
    )


def request_unknown_camera(
    ds: Dataset, request: Request
) -> Mapping[Entry, tuple[str, ...]]:
    """The entries that a plan of *request* reports as left out for their camera.

    :attr:`~.plan.Plan.unknown_camera` of the request's plan. The request is
    planned only when a read of the tracks leaves some entry out, and nothing is
    written.

    A report never stops what it accompanies. The plan refuses nothing, and a
    request that cannot be planned reports no entry, so that the driver records
    each step's own refusal.

    Args:
        ds: The dataset the request was submitted against.
        request: The request.
    """
    if request.tracks_run_id is not None:
        return {}
    try:
        if not unpinned_read(ds, tracks_rows(ds))[1]:
            return {}
        with definition_scope(ds, load=False, pins=request.definitions):
            recipe = load_recipe_for_request(ds.base_dir, request)
            if check_recipe(recipe, ignore_unavailable=True):
                return {}
            plan = plan_pipeline(
                ds,
                recipe,
                request=request,
                refuse=False,
                ignore_unavailable=True,
            )
            return plan.unknown_camera
    # Every failure, such as an index that cannot be decoded: what fails here
    # fails again where a step reads it, and is recorded and reported there.
    except Exception:
        return {}


def load_recipe_for_request(base_dir: Path | str, request: Request) -> Recipe:
    """The recipe this request names, checked against the digest that names it.

    Both faults refuse by name rather than proceeding. A missing file means the
    dataset no longer holds the pipeline it recorded, and a digest that does not
    match its contents means the file was edited underneath an open request --
    which would make every step below the edit resolve under a graph its
    predecessors never ran.

    The file matches when the recipe it holds digests to the name, or when the
    document as written does. The second reading covers a file that an earlier
    mosaic saved before a change to the canonical form, such as a new defaulted
    field or the normalization of numbers in ``params``: its bytes are still the
    bytes its name digests. An edit changes both digests and still refuses.

    Raises:
        StepRefused: ``recipe_missing`` or ``digest_mismatch``.
    """
    path = recipe_path(base_dir, request.recipe_digest)
    try:
        document = read_recipe_document(path)
        recipe = Recipe.model_validate(document)
    except (FileNotFoundError, ValueError) as exc:
        raise StepRefused(
            "recipe_missing",
            "",
            f"request {request.request_id!r} names recipe "
            f"{request.recipe_digest!r}, which cannot be read at {path}: {exc}",
            {"recipe_digest": request.recipe_digest, "path": str(path)},
        ) from exc
    found = recipe_digest(recipe)
    saved = document_digest(document)
    if request.recipe_digest not in {found, saved}:
        raise StepRefused(
            "digest_mismatch",
            "",
            f"the recipe at {path} digests to {found!r}, but request "
            f"{request.request_id!r} names {request.recipe_digest!r}. The file "
            f"was changed underneath an open request; submit a new one rather "
            f"than running half a graph against each version.",
            {
                "expected": request.recipe_digest,
                "found": found,
                "saved": saved,
                "path": str(path),
            },
        )
    return recipe


def step_argv(
    manifest_path: Path | str,
    request: Request,
    step_id: str,
    *,
    overwrite: bool = False,
    program: str | Sequence[str] = "mosaic",
    parallel: ParallelSettings | None = None,
) -> list[str]:
    """The command that runs one step of one request.

    Step-addressed rather than fully specified, and strictly more expressive for
    it: a spelled-out invocation has no flag for several of the arguments that
    reach a feature's identity, while a step that re-plans itself reads all of
    them out of the recipe.

    **The request is found from the manifest's parent, and there is deliberately
    no second path flag.** A path a queue does not know about is one it cannot
    translate for a substrate that mounts the dataset somewhere else, and that
    would break precisely where it is hardest to see.

    Args:
        manifest_path: The ``dataset.yaml`` the job will be given.
        request: The submission, for its id and this step's execution id.
        step_id: Which step to run.
        overwrite: Recompute even where a cached run exists. An argv flag rather
            than a recipe field, because overwriting is a property of an attempt.
        program: The command that runs mosaic: argv[0], or the words that the
            argv starts with, as ``[sys.executable, "-m", "mosaic"]``. A driver
            that knows where mosaic lives substitutes it.
        parallel: How many entries a step computes at once, and how. A flag
            rather than a recipe field, because the count belongs to the machine
            that runs the step. Nothing is added for one worker.

    Returns:
        The argv, ready to run.
    """
    argv = [
        *([program] if isinstance(program, str) else program),
        "run",
        "--json",
        "--manifest",
        str(manifest_path),
        "--graph-request",
        request.request_id,
        "--step",
        step_id,
        "--execution-id",
        request.execution_of(step_id),
    ]
    if request.owner:
        argv += ["--owner", request.owner]
    if overwrite:
        argv += ["--overwrite"]
    argv += parallel_flags(parallel)
    return argv

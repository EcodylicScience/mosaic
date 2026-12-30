"""Which superseded feature runs a recipe's plan may remove, and removing them.

A recipe's feature steps each name a run of a storage under ``features/``. The
other runs of those storages are **superseded** candidates. :func:`plan_cleanup`
reports each one as removable or as kept with its reason, and :func:`run_cleanup`
removes the ones a submission approved, after the request's steps have finished.

:func:`judge_runs` is the judging both share, over one replacement plan or
several. It judges one of two candidate sets: ``superseded``, the other runs of
the replacements' storages plus the retired runs (a submission's cleanup), or
``retired``, the runs the retired recipes' requests wrote, less every run a
replacement expects (a retirement without a submission).
:func:`remove_approved_runs` removes the approved runs for both.

Two recipes are versions of each other when they have the same digest or the same
non-empty ``name``. An unnamed recipe is a version only of itself. A candidate that
a request of another recipe recorded, binds or pins stays kept after that request's
hold lapses (``recipe_uses``). A candidate recorded by no request, such as a run
written by ``run_feature``, is judged by the other rules alone.

Only feature runs of the storages the recipe names are candidates, with one
addition. A submission may **retire** saved recipes by digest
(:mod:`~.retirement`): the runs their requests wrote are candidates wherever they
sit, including storages the recipe no longer names, and a request of a retired
recipe no longer keeps those runs as ``recipe_uses``. A retirement belongs to the
one submission and to its plan. Tracks, models, media and the storages of other
recipes are never candidates otherwise, and a run directory with no index rows is
not in the inventory and is left to ``mosaic reindex``. A run that the dataset
reads through a link (a record with a ``link_id``) is never a candidate, since its
directory belongs to the linked dataset, and it still keeps the runs it reads.

A candidate is kept, by the first rule that matches:

1. Its storage's step has no run id yet (``keeper_unresolved``), or the whole
   plan is held: a managed dataset (``managed_dataset``) or a request file that
   does not read (``request_unreadable``). A retired run in a storage the recipe
   does not name has no step, and this rule does not apply to it.
2. The request being cleaned up pins it (``bound``).
3. Its feature declares ``costly_fit``, or the catalog does not know its
   feature (``costly_fit``).
4. Its ``params.json`` is absent or unreadable, so it could not be computed
   again (``params_unknown``).
5. A run-log that may still run names it (``attempt_open``).
6. Another request holds it (``held_by_request``): a running or orphaned
   request whatever its age, for the runs it recorded, binds, pins or names in
   its steps' params, a running one also for every run of the features its recipe
   names, and an ended one for :data:`~.model.REQUEST_HOLD_FLOOR_HOURS` or
   ``min_age_hours``, whichever is longer.
7. A request of a recipe that is not a version of the planned one recorded,
   binds or pins it, at any age (``recipe_uses``). A request whose recipe file does not
   read keeps the runs it recorded the same way. A request of a retired recipe
   keeps only the runs it did not write, and the runs it bound or pinned.
8. It holds entries its replacement lacks (``wider_coverage``), or it is a
   scope-dependent fit over entries its replacement does not cover
   (``other_fit_scope``). An entry of several cameras is covered per camera, and
   tracks of unknown camera of such an entry are not covered. A retired run in a
   storage the recipe does not name has no replacement, and this rule does not apply
   to it.
9. It is younger than ``min_age_hours`` (``young``).
10. It is among the ``keep_newest`` newest superseded runs of its storage
    (``newest``).
11. A run that is kept, or a step of the plan, reads it, through ``inputs``, a
    params reference or its fit record, directly or through other runs
    (``read_by``).

A managed dataset keeps every candidate (``managed_dataset``) unless the judging
names its manager, the manifest's ``managed_by``.

When the runs are removed, an approved run is judged again. One that is no longer
in the feature index is kept as ``absent``. One still in it that the judging no
longer lists among the candidates, such as a retired run that a feature attempt
outside every request has named since, is kept as ``no_longer_candidate``, unless
an attempt or a run that reads it keeps it with that reason.

Planning is a read. It takes no lock and writes nothing, and its module imports
the standard library and pydantic alone; the inventory, the run-log readers and
the request store are imported inside the functions that use them. It never
imports the feature registry.
"""

from __future__ import annotations

import datetime
import os
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal

from mosaic.core.entry import Entry
from mosaic.core.narrowing import is_str_mapping

from ..dataset_lock import shared_dataset_lock
from ..definitions.scope import definition_scope, scope_version_slugs
from ..definitions.store import is_definition_slug
from ..error_kind import ClassifiedError
from ..feature_run_removal import removal_label
from ..storage_names import SHORTENED_MARKER, feature_slug_of
from .covered_cameras import CoveredCameras, Replacement
from .model import REQUEST_HOLD_FLOOR_HOURS, CleanupPolicy, FeatureStepSpec

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset
    from mosaic.core.scope import Scope
    from mosaic.runlog import RunLogSnapshot

    from ..feature_run_removal import AfterCommit, RemovedRun
    from ..fit_scope import FitScope
    from ..inventory.cache import InventoryCache
    from mosaic.runlog import JsonlRunLog

    from ..job import CancelToken
    from ..inventory.model import AnyRecord
    from ..inventory.params import RunParams
    from ..label_series import LabelRevisionRef
    from .compatibility import DeclarationCatalog
    from .model import BoundRef, CleanupTarget, Recipe, Request
    from .plan import Plan
    from .rollup import RequestRollup

__all__ = [
    "CLEANUP_KIND",
    "CandidateSet",
    "CleanupOutcome",
    "CleanupPlan",
    "KeptReason",
    "RemovalWatch",
    "SupersededRun",
    "judge_runs",
    "plan_cleanup",
    "plan_with_cleanup",
    "read_prior_removals",
    "remove_approved_runs",
    "run_cleanup",
]

CLEANUP_KIND: Final = "feature-cleanup"
"""The ``kind`` a cleanup's run-log records."""

FEATURE_ATTEMPT_KIND: Final = "feature"
"""The ``kind`` a feature run's run-log records, before it names its run."""

type KeptReason = Literal[
    "keeper",
    "keeper_unresolved",
    "managed_dataset",
    "request_unreadable",
    "bound",
    "costly_fit",
    "params_unknown",
    "attempt_open",
    "held_by_request",
    "recipe_uses",
    "wider_coverage",
    "other_fit_scope",
    "young",
    "newest",
    "read_by",
    "absent",
    "no_longer_candidate",
]
"""Why a superseded run is kept. ``keeper``, ``absent`` and ``no_longer_candidate``
are answered only when the runs are removed: an approved run a plan now expects,
one already gone, and one still indexed that the judging no longer lists."""

type CandidateSet = Literal["superseded", "retired"]
"""Which runs a judging considers: the other runs of the replacements' storages
and the retired runs (``superseded``), or the retired runs alone (``retired``)."""

_FROM: Final = "__from__"
"""What joins a feature's slug to the storages it reads in a storage name."""


@dataclass(frozen=True, slots=True)
class SupersededRun:
    """One run of a planned storage that the plan does not expect.

    Attributes:
        step_id: The first step of the plan writing to its storage.
        storage: Its storage name under ``features/``.
        run_id: The run.
        removable: Whether a cleanup may remove it.
        reason: ``superseded`` when removable, otherwise why it is kept.
        detail: What made the reason so, in a sentence; ``""`` when removable.
        bytes: The bytes its directory holds.
        entries: How many entries its index rows name.
        finished_at: When it finished, ``""`` for a run that did not.
        superseded_by: The run or runs the plan expects in its storage.
        retired_by: The digest of the retired recipe whose request wrote it,
            ``""`` for a run no retirement reached. A retired run in a storage
            the recipe does not name has an empty ``step_id`` and
            ``superseded_by``.
    """

    step_id: str
    storage: str
    run_id: str
    removable: bool
    reason: KeptReason | Literal["superseded"]
    detail: str
    bytes: int
    entries: int
    finished_at: str
    superseded_by: str
    retired_by: str = ""


@dataclass(frozen=True, slots=True)
class CleanupPlan:
    """Every superseded run of a plan's storages, and the policy that judged them.

    Attributes:
        policy: The age and recency the runs were judged under.
        runs: One record per superseded run, removable ones first in each
            storage, then the newest.
        retired: The digests of the recipes the plan retired, sorted.
    """

    policy: CleanupPolicy
    runs: tuple[SupersededRun, ...] = ()
    retired: tuple[str, ...] = ()

    @property
    def removable(self) -> tuple[SupersededRun, ...]:
        """The runs a cleanup may remove."""
        return tuple(run for run in self.runs if run.removable)

    @property
    def kept(self) -> tuple[SupersededRun, ...]:
        """The runs kept, each with its reason."""
        return tuple(run for run in self.runs if not run.removable)

    @property
    def removable_bytes(self) -> int:
        """The bytes the removable runs hold."""
        return sum(run.bytes for run in self.removable)

    @property
    def kept_bytes(self) -> int:
        """The bytes the kept runs hold."""
        return sum(run.bytes for run in self.kept)


def plan_with_cleanup(
    ds: Dataset,
    recipe: Recipe,
    *,
    cleanup: CleanupPolicy | None,
    scope: Scope | None = None,
    request: Request | None = None,
    inventory: InventoryCache | None = None,
    catalog: DeclarationCatalog | None = None,
    refuse: bool = True,
    step_scopes: Mapping[str, Scope] | None = None,
    now: datetime.datetime | None = None,
    retire: Iterable[str] = (),
    bind: Mapping[str, BoundRef] | None = None,
    tracks_run_id: str | None = None,
    labels_run_ids: Mapping[str, str] | None = None,
    tag_revision: LabelRevisionRef | None = None,
    scoring_revisions: Mapping[str, int] | None = None,
    pins: Mapping[str, str] | None = None,
    refit: Iterable[str] | None = None,
    applies_request_id: str | None = None,
) -> Plan:
    """Plan *recipe*, and report its superseded runs when *cleanup* is given.

    The one entry point the CLI's ``pipeline plan``, the MCP ``plan_recipe`` and
    ``submit_pipeline`` and :func:`~.request.submit_request` share, so all four
    judge the same runs the same way.

    Args:
        ds: The dataset.
        recipe: The graph.
        cleanup: The policy to judge superseded runs under, or ``None`` to
            plan without them, which leaves the plan and its fingerprint as
            :func:`~.plan.plan_pipeline` returns them.
        scope: As for :func:`~.plan.plan_pipeline`.
        request: As for :func:`~.plan.plan_pipeline`. Its binds are kept, and
            its own request file holds nothing.
        inventory: As for :func:`~.plan.plan_pipeline`.
        catalog: As for :func:`~.plan.plan_pipeline`.
        refuse: As for :func:`~.plan.plan_pipeline`.
        step_scopes: As for :func:`~.plan.plan_pipeline`.
        now: The instant ages are judged at. ``None`` reads the clock.
        retire: The digests of saved recipes to retire: the runs their requests
            wrote are judged wherever they sit
            (:func:`~.retirement.validate_retirement` lists what is refused).
            It needs *cleanup*, and it belongs to this plan alone.
        bind: As for :func:`~.plan.plan_pipeline`.
        tracks_run_id: As for :func:`~.plan.plan_pipeline`.
        labels_run_ids: As for :func:`~.plan.plan_pipeline`.
        tag_revision: As for :func:`~.plan.plan_pipeline`.
        scoring_revisions: As for :func:`~.plan.plan_pipeline`.
        pins: As for :func:`~.plan.plan_pipeline`.
        refit: As for :func:`~.plan.plan_pipeline`.
        applies_request_id: As for :func:`~.plan.plan_pipeline`.

    Returns:
        The plan, with ``cleanup`` set when *cleanup* was given.

    Raises:
        RetireNeedsCleanup: *retire* is given without *cleanup*.
        RetireUnknownRecipe: A digest is not that of a saved recipe that reads.
        RetireOwnRecipe: A digest is *recipe*'s own.
        RetireOpenRecipe: A retired recipe has a request that has not ended.
    """
    from ..inventory.cache import InventoryCache
    from .digest import recipe_digest
    from .plan import plan_pipeline
    from .resolve import declaration_catalog
    from .retirement import validate_retirement

    retired = validate_retirement(
        ds.base_dir, recipe_digest(recipe), retire, cleanup=cleanup is not None
    )
    held = InventoryCache(ds) if inventory is None else inventory
    declarations = declaration_catalog() if catalog is None else catalog
    plan = plan_pipeline(
        ds,
        recipe,
        scope=scope,
        request=request,
        inventory=held,
        catalog=declarations,
        refuse=refuse,
        step_scopes=step_scopes,
        bind=bind,
        tracks_run_id=tracks_run_id,
        labels_run_ids=labels_run_ids,
        tag_revision=tag_revision,
        scoring_revisions=scoring_revisions,
        pins=pins,
        refit=refit,
        applies_request_id=applies_request_id,
    )
    if cleanup is None:
        return plan
    with definition_scope(ds, load=False):
        found = plan_cleanup(
            ds,
            plan,
            policy=cleanup,
            inventory=held,
            catalog=declarations,
            recipe_name=recipe.name,
            own_request=request,
            now=now,
            retire=retired,
            retired_before=request.created_at if request is not None else "",
        )
    return replace(plan, cleanup=found)


def plan_cleanup(
    ds: Dataset,
    plan: Plan,
    *,
    policy: CleanupPolicy,
    inventory: InventoryCache,
    catalog: DeclarationCatalog,
    recipe_name: str,
    own_request: Request | None = None,
    recorded: Mapping[str, str] | None = None,
    now: datetime.datetime | None = None,
    short_storages: Iterable[str] = (),
    retire: Collection[str] = (),
    retired_before: str = "",
) -> CleanupPlan:
    """Judge every superseded run of *plan*'s feature storages. Writes nothing.

    With *retire*, the runs that the retired recipes' requests wrote are judged
    too, wherever they sit. The rules are listed in the module docstring, and the
    first that matches is the reason a run is kept. Every kept run is reported
    with it. A run of a feature definition is judged from the sidecar of the
    version it recorded. The caller must call it within a definition scope of *ds*.

    Args:
        ds: The planned dataset.
        plan: The plan, whose feature steps' run ids are the runs to keep.
        policy: The age and recency rules.
        inventory: The held inventory the plan read, which lists the runs.
        catalog: The declarations, for ``costly_fit``.
        recipe_name: The planned recipe's ``name``. A request of a saved recipe
            with this name, when it is not empty, holds its runs only for its
            hold window.
        own_request: The request being cleaned up: its binds are kept, and its
            own file and attempts hold nothing.
        recorded: The run id each step's attempt recorded, which replaces the
            plan's prediction for that step.
        now: The instant ages are judged at. ``None`` reads the clock.
        short_storages: Storages whose run in this request lost entries or was
            computed without them. Each of their candidates is kept as
            ``wider_coverage``.
        retire: The recipes retired, as their current digests
            (:func:`~.retirement.validate_retirement` returns them). The runs
            their requests wrote are candidates too, wherever they sit. Nothing
            is validated here, because a cleanup that judges again must keep a
            run, not fail, when a retired recipe has a request open by then.
        retired_before: The ``created_at`` of *own_request*. A request of a
            retired recipe created at or after it is not retired. ``""`` for none.

    Returns:
        The superseded runs, removable or kept.
    """
    return judge_runs(
        ds,
        (plan,),
        policy=policy,
        inventory=inventory,
        catalog=catalog,
        candidates="superseded",
        planned_digest=plan.recipe_digest,
        planned_name=recipe_name,
        own_request=own_request,
        recorded=recorded,
        now=now,
        short_storages=short_storages,
        retire=retire,
        retired_before=retired_before,
    )


def judge_runs(
    ds: Dataset,
    replacements: Sequence[Plan],
    *,
    policy: CleanupPolicy,
    inventory: InventoryCache,
    catalog: DeclarationCatalog,
    candidates: CandidateSet,
    planned_digest: str,
    planned_name: str,
    own_request: Request | None = None,
    recorded: Mapping[str, str] | None = None,
    now: datetime.datetime | None = None,
    short_storages: Iterable[str] = (),
    retire: Collection[str] = (),
    retired_before: str = "",
    manager: str = "",
) -> CleanupPlan:
    """Judge the candidate runs against *replacements*. Writes nothing.

    The runs each replacement's feature steps expect are kept, unioned per
    storage, and are never candidates. The rules are listed in the module
    docstring, and the first that matches is the reason a run is kept. A run of
    a feature definition is judged from the sidecar of the version it recorded.
    The caller must call it within a definition scope of *ds*.

    Args:
        ds: The dataset.
        replacements: The plans whose runs are kept. A candidate in a storage
            one of them names is judged against what they expect there.
        policy: The age and recency rules.
        inventory: The held inventory the plans read, which lists the runs.
        catalog: The declarations, for ``costly_fit``.
        candidates: ``superseded`` judges the other runs of the replacements'
            storages and the retired runs; ``retired`` judges the retired runs
            alone.
        planned_digest: The digest of the recipe being planned. A request of
            it, or of a saved recipe that digests to it now, holds its runs only
            for its hold window. ``""`` names no recipe.
        planned_name: The planned recipe's ``name``. A request of a saved recipe
            with this name, when it is not empty, holds its runs only for its
            hold window.
        own_request: The request being cleaned up: its binds are kept, and its
            own file and attempts hold nothing.
        recorded: The run id each step's attempt recorded, which replaces the
            plan's prediction for that step. It names the steps of one plan.
        now: The instant ages are judged at. ``None`` reads the clock.
        short_storages: Storages whose run in this request lost entries or was
            computed without them. Each of their candidates is kept as
            ``wider_coverage``.
        retire: The recipes retired, as their current digests. The runs their
            requests wrote are candidates, wherever they sit. Nothing is
            validated here, because a judging that runs again must keep a run,
            not fail, when a retired recipe has a request open by then.
        retired_before: A request of a retired recipe created at or after this
            instant is not retired. ``""`` for none.
        manager: The manager the judging acts for. It lifts the
            ``managed_dataset`` hold when it equals the manifest's
            ``managed_by``. ``""`` lifts nothing.

    Returns:
        The candidate runs, removable or kept.

    Raises:
        ValueError: *recorded* is given with other than one replacement.
    """
    from ..feature_run_removal import run_bytes
    from ..fit_scope import read_fit_scope
    from ..inventory.scan import GLOBAL_ENTRY

    moment = now or datetime.datetime.now(datetime.UTC)
    keepers = _keepers(replacements, recorded)
    records = inventory.get().of_kind("feature")
    for record in records:
        keeper = keepers.get(record.name)
        if keeper is not None and record.run_id in keeper.run_ids:
            held = frozenset(_entries_of(record) - {GLOBAL_ENTRY})
            keeper.entries.update(held)
            keeper.replacement.runs.append(((record.name, record.run_id), held))
    base = ds.base_dir
    own_id = own_request.request_id if own_request is not None else ""
    retiring = frozenset(retire)
    request_holds = partial(
        _request_holds,
        base,
        now=moment,
        hold_hours=max(policy.min_age_hours, REQUEST_HOLD_FLOOR_HOURS),
        exclude=own_id,
        planned_digest=planned_digest,
        planned_name=planned_name,
        retire=retiring,
        retired_before=retired_before,
    )
    # A retirement needs the requests read before the candidates are known. A plain
    # plan with nothing to judge reads none.
    holds = request_holds() if retiring else None
    # A run a link holds is never judged here: its directory belongs to the
    # linked dataset. It still reads what it names, so ``records`` keeps it.
    own = [record for record in records if not record.link_id]
    judged: list[AnyRecord] = []
    if candidates == "superseded":
        judged.extend(
            record
            for record in own
            if record.name in keepers and not _expects(keepers, record)
        )
    if holds is not None:
        # A retired run in a storage a replacement names is already among the
        # superseded candidates.
        judged.extend(
            record
            for record in own
            if (record.name, record.run_id) in holds.retired
            and not _expects(keepers, record)
            and (candidates == "retired" or record.name not in keepers)
        )
    if not judged:
        return CleanupPlan(policy=policy, retired=tuple(sorted(retiring)))

    bound = _bound_pairs(own_request)
    if holds is None:
        holds = request_holds()
    whole = _whole_plan_hold(ds, holds, manager)
    opened, unnamed = _open_attempts(base, now=moment)
    short = frozenset(short_storages)
    ranks = _newest_ranks(judged)
    fits: dict[tuple[str, str], FitScope | None] = {}
    cameras = CoveredCameras(ds)

    decided: dict[tuple[str, str], tuple[str, str]] = {}
    for record in judged:
        key = (record.name, record.run_id)
        keeper = keepers.get(record.name)
        fit = read_fit_scope(record.run_root) if record.run_root is not None else None
        fits[key] = fit
        decided[key] = whole or _first_reason(
            record,
            keeper=keeper,
            bound=bound,
            catalog=catalog,
            opened=opened,
            holds=holds,
            short=record.name in short,
            fit=fit,
            cameras=cameras,
            policy=policy,
            rank=ranks[key],
            moment=moment,
            global_entry=GLOBAL_ENTRY,
        )

    _keep_what_is_read(ds, records, decided, opened, unnamed, fits, replacements)

    runs: list[SupersededRun] = []
    for record in judged:
        key = (record.name, record.run_id)
        reason, detail = decided[key]
        keeper = keepers.get(record.name)
        size = run_bytes(record.run_root)[0] if record.run_root is not None else 0
        runs.append(
            SupersededRun(
                step_id=keeper.step_id if keeper is not None else "",
                storage=record.name,
                run_id=record.run_id,
                removable=reason == "superseded",
                reason=_reason(reason),
                detail=detail,
                bytes=size,
                entries=len(_entries_of(record) - {GLOBAL_ENTRY}),
                finished_at=record.finished_at,
                superseded_by=(
                    ", ".join(sorted(keeper.run_ids)) if keeper is not None else ""
                ),
                retired_by=holds.retired.get(key, ""),
            )
        )
    runs.sort(
        key=lambda run: (
            run.storage,
            not run.removable,
            -_timestamp(run.finished_at),
            run.run_id,
        )
    )
    return CleanupPlan(policy=policy, runs=tuple(runs), retired=tuple(sorted(retiring)))


# --- running a cleanup ---------------------------------------------------------------


type CleanupStatus = Literal["finished", "failed", "cancelled"]
"""How a cleanup that ran ended."""


@dataclass(frozen=True, slots=True)
class CleanupOutcome:
    """What one run of a cleanup or a retirement did.

    Attributes:
        execution_id: The attempt whose run-log records each run: the request's
            cleanup, or the retirement op's attempt.
        status: How it ended.
        removed: The runs it removed.
        pending: The runs whose rows' drop an attempt in a batch recorded, as
            ``storage/run_id``, and whose directories its own commit's end deletes.
            Empty outside attempt mode. The attempt's run-log records each
            deletion, so ``removed`` lists only what is already deleted.
        kept: The approved runs it kept, as ``(storage, run_id, reason)``.
        failed: The approved runs whose removal raised, as ``storage/run_id``.
        error: What failed a request's cleanup as a whole, ``""`` otherwise.
            :func:`run_cleanup` records the failure and returns it. A retirement
            raises instead, so its outcome never carries one.
    """

    execution_id: str
    status: CleanupStatus
    removed: tuple[RemovedRun, ...] = ()
    pending: tuple[str, ...] = ()
    kept: tuple[tuple[str, str, str], ...] = ()
    failed: tuple[str, ...] = ()
    error: str = ""


def run_cleanup(
    ds: Dataset,
    request: Request,
    *,
    token: CancelToken,
    inventory: InventoryCache | None = None,
    catalog: DeclarationCatalog | None = None,
    now: datetime.datetime | None = None,
) -> CleanupOutcome:
    """Remove the superseded runs that *request* approved, after its steps finished.

    The request is planned again with the run ids its attempts recorded, and only
    the approved runs that the plan still finds removable are removed
    (:func:`~mosaic.core.pipeline.feature_run_removal.remove_feature_run`). Every
    other approved run is recorded kept with its reason, and the set removed never
    grows past the one approved. Before each removal the attempts that may still
    run, or that ended since the cleanup began, are read again, and a run one of
    them names or reads is kept, as is a run that a request submitted since holds.
    A removal that an earlier attempt began is finished only under the same
    checks, and never for a run the plan now expects. The keepers whose
    directories existed before are checked to exist after. It judges in the
    definition scope of *ds*, nested in the caller's, with the digests that
    *request* pinned, and loads no definition.

    The removals hold the dataset lock shared, so a cleanup beside a running
    ``reconcile --apply`` is refused and returned ``failed``, naming the holder.

    A run whose removal raises is recorded as a lost entry and the cleanup goes
    on. The cancel token is read between runs. The cleanup runs again from its
    run-log: a run it removed is not removed twice, and a removal it began is
    finished.

    Args:
        ds: The dataset.
        request: The request, whose ``cleanup`` is set.
        token: Fired to stop between runs.
        inventory: A held inventory, revalidated by the plan.
        catalog: The declarations.
        now: The instant ages are judged at. ``None`` reads the clock.

    Returns:
        What it removed and kept, and how it ended. A failure of the cleanup
        as a whole is recorded and returned, not raised, because a failed
        cleanup does not fail the request.

    Raises:
        ValueError: *request* has no cleanup.
    """
    import json
    import socket
    import traceback

    from mosaic.runlog import JsonlRunLog, run_log_path

    from ..markers import current_boot_id, current_pid_namespace

    spec = request.cleanup
    if spec is None:
        raise ValueError(f"request {request.request_id!r} has no cleanup")
    base = ds.base_dir
    with JsonlRunLog(run_log_path(base, spec.execution_id), spec.execution_id) as log:
        # The boot and the pid namespace, as a step records them, so a cancel
        # signals this process and no other that reuses its pid.
        log.started(
            kind=CLEANUP_KIND,
            target=request.request_id,
            owner=request.owner,
            host=socket.gethostname(),
            pid=os.getpid(),
            boot_id=current_boot_id(),
            pid_ns=current_pid_namespace(),
        )
        log.set_total(len(spec.approved))
        prior = read_prior_removals(base, spec.execution_id)
        try:
            with (
                shared_dataset_lock(
                    base, purpose=f"{CLEANUP_KIND} {request.request_id}"
                ),
                definition_scope(ds, load=False, pins=request.definitions),
            ):
                outcome = _remove_approved(
                    ds,
                    request,
                    log=log,
                    token=token,
                    prior=prior,
                    inventory=inventory,
                    catalog=catalog,
                    now=now,
                )
        except Exception as error:
            blob = json.dumps(
                {
                    "type": type(error).__name__,
                    "message": str(error)[:2000],
                    "traceback": traceback.format_exc()[:8000],
                }
            )
            log.failed(blob)
            return CleanupOutcome(
                execution_id=spec.execution_id, status="failed", error=str(error)
            )
        if outcome.status == "cancelled":
            log.cancelled()
        else:
            log.finished()
        return outcome


def read_prior_removals(base: Path, execution_id: str) -> dict[tuple[str, str], str]:
    """Read the removals an attempt recorded before, by ``(storage, run_id)``.

    Args:
        base: The dataset's base directory.
        execution_id: The attempt whose run-log is read.

    Returns:
        The state of each removal the attempt recorded, so a run is not removed
        twice and a removal it began is finished.
    """
    from mosaic.runlog import read_removal_records, run_log_dir

    return {
        (record["feature"], record["run_id"]): record["state"]
        for record in read_removal_records(run_log_dir(base), execution_id)
    }


def _remove_approved(
    ds: Dataset,
    request: Request,
    *,
    log: JsonlRunLog,
    token: CancelToken,
    prior: Mapping[tuple[str, str], str],
    inventory: InventoryCache | None,
    catalog: DeclarationCatalog | None,
    now: datetime.datetime | None,
) -> CleanupOutcome:
    """Judge *request*'s plan again and remove each approved run still removable."""
    from ..inventory.cache import InventoryCache
    from .plan import plan_pipeline
    from .request import load_recipe_for_request
    from .resolve import declaration_catalog
    from .rollup import request_rollup

    spec = request.cleanup
    assert spec is not None
    base = ds.base_dir
    held = InventoryCache(ds) if inventory is None else inventory
    declarations = declaration_catalog() if catalog is None else catalog
    # Before the runs are judged, so an attempt or a request that appears
    # between the judging and a removal is read again before that removal.
    watch = RemovalWatch(base, exclude=request.request_id)
    recipe = load_recipe_for_request(base, request)
    rollup = request_rollup(base, request)
    recorded = {
        attempt.step_id: attempt.run_id for attempt in rollup.steps if attempt.run_id
    }
    plan = plan_pipeline(
        ds, recipe, request=request, inventory=held, catalog=declarations, refuse=False
    )
    short = {
        plan.step(attempt.step_id).storage_name
        for attempt in rollup.steps
        if (attempt.entries_failed > 0 or attempt.entries_excluded > 0)
        and attempt.step_id in plan.run_ids
    }
    found = plan_cleanup(
        ds,
        plan,
        policy=spec.policy,
        inventory=held,
        catalog=declarations,
        recipe_name=recipe.name,
        own_request=request,
        recorded=recorded,
        now=now,
        short_storages=short,
        retire=spec.retired,
        retired_before=request.created_at,
    )
    return remove_approved_runs(
        ds,
        spec.approved,
        execution_id=spec.execution_id,
        judged=found,
        replacements=(plan,),
        recorded=recorded,
        watch=watch,
        inventory=held,
        log=log,
        token=token,
        prior=prior,
        progress=lambda done, total: log.heartbeat(done, total),
        label=f"the cleanup of request {request.request_id}",
    )


def _kept_if_held(
    after_commit: AfterCommit | None,
    ds: Dataset,
    key: tuple[str, str],
    watch: RemovalWatch,
    log: JsonlRunLog,
) -> AfterCommit | None:
    """*after_commit*, extended to keep a run that is held by the time its step runs.

    A run's directory is deleted after its commit, which can end well after the
    rows' drop was recorded. The step reads *watch* again, and a run that something
    began to read or write since is kept, and the run-log records it as kept.
    """
    if after_commit is None:
        return None

    def register(label: str, step: Callable[[], None]) -> None:
        def guarded() -> None:
            hold = watch.holding(ds, key)
            if hold is None:
                step()
                return
            reason, detail = hold
            log.run_kept(feature=key[0], run_id=key[1], reason=reason, detail=detail)

        after_commit(label, guarded)

    return register


def _tally(
    done: RemovedRun | None,
    target: CleanupTarget,
    removed: list[RemovedRun],
    pending: list[str],
) -> None:
    """List *target* as removed, or as pending when its deletion follows a commit."""
    if done is None:
        pending.append(removal_label(target.storage, target.run_id))
    else:
        removed.append(done)


def _record_lost_removal(
    failed: list[str], log: JsonlRunLog, target: CleanupTarget, error: Exception
) -> None:
    """Record *target*'s removal as a lost entry: in *failed* and as an ``entry_error``."""
    import json

    entry = removal_label(target.storage, target.run_id)
    failed.append(entry)
    log.entry_failed(
        entry, json.dumps({"type": type(error).__name__, "message": str(error)})
    )


def remove_approved_runs(
    ds: Dataset,
    approved: Sequence[CleanupTarget],
    *,
    execution_id: str,
    judged: CleanupPlan,
    replacements: Sequence[Plan],
    recorded: Mapping[str, str] | None = None,
    watch: RemovalWatch,
    inventory: InventoryCache,
    log: JsonlRunLog,
    token: CancelToken,
    prior: Mapping[tuple[str, str], str],
    progress: Callable[[int, int], None],
    label: str,
    after_commit: AfterCommit | None = None,
) -> CleanupOutcome:
    """Remove each approved run still removable, recording every one in *log*.

    An approved run is removed only when *judged* lists it removable and nothing
    has begun to read or write it since *watch* began. Every other approved run
    is recorded kept with its reason: the reason *judged* gives, ``keeper`` for a
    run a replacement now expects, ``absent`` for a run no longer in the feature
    index, and ``no_longer_candidate`` for one still in it that *judged* does not
    list, unless an attempt or a run that reads it keeps it with that reason. A
    removal *prior* records as begun is finished only for a run whose rows are
    gone. The cancel token is read between runs, and a run whose removal raises
    is recorded as a lost entry while the others go on.

    Args:
        ds: The dataset.
        approved: The runs approved for removal, in order.
        execution_id: The attempt whose run-log *log* is.
        judged: The runs judged again, after *watch* began.
        replacements: The plans the runs were judged against. A run they
            expect is never removed, and their runs on disk are checked to be
            there after.
        recorded: The run id each step's attempt recorded, which replaces the
            plan's prediction for that step. It names the steps of one plan.
        watch: What may read a run, begun before the judging.
        inventory: The held inventory the judging read.
        log: The run-log that records each run.
        token: Fired to stop between runs.
        prior: The state of each removal that this attempt recorded before, by
            ``(storage, run_id)``.
        progress: Called with the runs done and their total after each run.
        label: What names the work in an error, as "the cleanup of request X".
        after_commit: Given by a caller in attempt mode: a run's rows are dropped
            through its rows file and its directory deleted once the attempt's
            own commit ends ``finished``
            (:func:`~mosaic.core.pipeline.feature_run_removal.remove_feature_run`).
            Such a run is listed in ``pending`` and not in ``removed``.

    Returns:
        What it removed, kept and failed to remove, and whether it was cancelled.

    Raises:
        ValueError: *recorded* is given with other than one replacement.
        RuntimeError: A run a replacement expects, whose directory existed
            before, is gone after.
    """
    from ..feature_run_removal import finish_feature_run_removal, remove_feature_run
    from ..index import feature_run_root
    from ..inventory.params import read_run_params

    keepers = _keepers(replacements, recorded)
    judged_runs = {(run.storage, run.run_id): run for run in judged.runs}
    indexed = {
        (record.name, record.run_id) for record in inventory.get().of_kind("feature")
    }
    kept_roots = [
        feature_run_root(ds, storage, run_id)
        for storage, keeper in keepers.items()
        for run_id in keeper.run_ids
        if feature_run_root(ds, storage, run_id).is_dir()
    ]

    removed: list[RemovedRun] = []
    pending: list[str] = []
    kept: list[tuple[str, str, str]] = []
    failed: list[str] = []
    status: CleanupStatus = "finished"
    total = len(approved)
    for done, target in enumerate(approved, start=1):
        if token.is_cancelled():
            status = "cancelled"
            break
        key = (target.storage, target.run_id)
        run_root = feature_run_root(ds, target.storage, target.run_id)
        judged_run = judged_runs.get(key)
        reason, detail = "", ""
        if prior.get(key) == "removed":
            pass
        elif judged_run is not None and not judged_run.removable:
            reason, detail = judged_run.reason, judged_run.detail
        elif _expects_run(keepers, target.storage, target.run_id):
            reason, detail = "keeper", "a replacement's plan now expects it"
        elif judged_run is None and key in indexed:
            reason, detail = (
                watch.holding(ds, key)
                or _read_by_any(inventory.get().of_kind("feature"), key)
                or (
                    "no_longer_candidate",
                    "it is still indexed, and the judging no longer lists it "
                    "among the candidates",
                )
            )
        elif judged_run is None:
            if prior.get(key) in ("interrupted", "failed"):
                # Its rows are gone and its files may not be: finish only what
                # nothing has started to read or write since.
                hold = watch.holding(ds, key) or _read_by_any(
                    inventory.get().of_kind("feature"), key
                )
                if hold is not None:
                    reason, detail = hold
                else:
                    try:
                        finished = finish_feature_run_removal(
                            ds,
                            target.storage,
                            target.run_id,
                            log=log,
                            after_commit=_kept_if_held(
                                after_commit, ds, key, watch, log
                            ),
                        )
                        _tally(finished, target, removed, pending)
                    except (OSError, RuntimeError) as error:
                        _record_lost_removal(failed, log, target, error)
            else:
                reason, detail = "absent", "it is no longer in the feature index"
        else:
            hold = watch.holding(ds, key)
            params = read_run_params(run_root).params
            if hold is not None:
                reason, detail = hold
            elif params is None:
                reason, detail = "params_unknown", "its params.json no longer reads"
            else:
                try:
                    done_run = remove_feature_run(
                        ds,
                        target.storage,
                        target.run_id,
                        params=params,
                        log=log,
                        reason="retired" if judged_run.retired_by else "superseded",
                        superseded_by=judged_run.superseded_by,
                        retired=judged_run.retired_by,
                        after_commit=_kept_if_held(after_commit, ds, key, watch, log),
                    )
                    _tally(done_run, target, removed, pending)
                except (OSError, RuntimeError) as error:
                    _record_lost_removal(failed, log, target, error)
        if reason:
            kept.append((target.storage, target.run_id, reason))
            log.run_kept(
                feature=target.storage,
                run_id=target.run_id,
                reason=reason,
                detail=detail,
            )
        progress(done, total)

    lost = [root for root in kept_roots if not root.is_dir()]
    if lost:
        raise RuntimeError(
            f"{label} left kept runs missing: {', '.join(str(root) for root in lost)}"
        )
    return CleanupOutcome(
        execution_id=execution_id,
        status=status,
        removed=tuple(removed),
        pending=tuple(pending),
        kept=tuple(kept),
        failed=tuple(failed),
    )


class RemovalWatch:
    """What may read a run, read again before each removal.

    An attempt that may still run, or one that ended after the watch began, is
    read for the run it names and the runs it reads; one already ended when the
    watch began is not read again. A request file that appeared after the watch
    began holds its binds, its recorded runs and every run of the features its
    recipe names, and one that does not read holds every run. The watch begins
    before the runs are judged, so nothing that appears between the judging and
    a removal is missed.

    Args:
        base_dir: The dataset root.
        exclude: The request whose file holds nothing, the one being cleaned
            up; ``""`` for none.
    """

    def __init__(self, base_dir: Path, *, exclude: str) -> None:
        from mosaic.runlog import TERMINAL_STATUSES, reduce_run_log, run_log_dir

        from .store import requests_root

        self._base: Path = base_dir
        self._runs: Path = run_log_dir(base_dir)
        self._requests: Path = requests_root(base_dir)
        self._exclude: str = exclude
        self._ended: set[str] = set()
        for path in sorted(self._runs.glob("*.jsonl")):
            snapshot = reduce_run_log(path)
            if snapshot is not None and snapshot["status"] in TERMINAL_STATUSES:
                self._ended.add(path.stem)
        self._known_requests: frozenset[str] = frozenset(self._request_names())

    def _request_names(self) -> list[str]:
        if not self._requests.is_dir():
            return []
        return sorted(path.stem for path in self._requests.glob("*.json"))

    def holding(self, ds: Dataset, key: tuple[str, str]) -> tuple[str, str] | None:
        """Why run *key* must be kept now, as ``(reason, detail)``, or ``None``."""
        return self._attempt_holding(ds, key) or self._request_holding(key)

    def _attempt_holding(
        self, ds: Dataset, key: tuple[str, str]
    ) -> tuple[str, str] | None:
        from mosaic.runlog import TERMINAL_STATUSES, reduce_run_log

        features = ds.get_root("features")
        for path in sorted(self._runs.glob("*.jsonl")):
            name = path.stem
            if name in self._ended:
                continue
            snapshot = reduce_run_log(path)
            if snapshot is None:
                continue
            ended = snapshot["status"] in TERMINAL_STATUSES
            if not ended and not _may_still_run(snapshot):
                continue
            run_id = snapshot["run_id"]
            if not run_id:
                if (
                    not ended
                    and snapshot["kind"] == FEATURE_ATTEMPT_KIND
                    and _reads_of(snapshot["target"], None, None).covers(*key)
                ):
                    return (
                        "attempt_open",
                        f"attempt {name} has not named its run and may read it",
                    )
                continue
            storage = snapshot["target"]
            if (storage, run_id) == key:
                return ("attempt_open", f"attempt {name} writes run {run_id}")
            reads = _attempt_reads(features, storage, run_id)
            if reads is not None and reads.covers(*key):
                return ("attempt_open", f"attempt {name} reads it")
        return None

    def _request_holding(self, key: tuple[str, str]) -> tuple[str, str] | None:
        from .request import load_recipe_for_request
        from .rollup import request_rollup
        from ..refusal import StepRefused
        from .store import RequestUnreadable, load_request

        slug = feature_slug_of(key[0])
        for name in self._request_names():
            if name in self._known_requests or name == self._exclude:
                continue
            label = f"request {name}, submitted during the cleanup,"
            try:
                request = load_request(self._base, name)
                recipe = load_recipe_for_request(self._base, request)
            except (RequestUnreadable, StepRefused, OSError) as error:
                return ("request_unreadable", f"{label} does not read: {error}")
            if any(
                (bound.feature, bound.run_id) == key for bound in request.bind.values()
            ):
                return ("held_by_request", f"{label} pins it")
            rollup = request_rollup(self._base, request)
            if any((attempt.target, attempt.run_id) == key for attempt in rollup.steps):
                return ("held_by_request", f"{label} recorded it")
            for step in recipe.steps:
                if (
                    isinstance(step, FeatureStepSpec)
                    and _storage_slug_of(step.feature) == slug
                ):
                    return ("held_by_request", f"{label} runs {slug}")
                if _literal_reads(step.params).covers(*key):
                    return ("held_by_request", f"{label} names it")
        return None


def _read_by_any(
    records: Iterable[AnyRecord], key: tuple[str, str]
) -> tuple[str, str] | None:
    """The first feature run in *records* that reads run *key*, as a kept reason."""
    from ..fit_scope import read_fit_scope

    for record in records:
        if (record.name, record.run_id) == key:
            continue
        fit = read_fit_scope(record.run_root) if record.run_root is not None else None
        if _reads_of(record.name, record.params, fit).covers(*key):
            return ("read_by", f"run {record.name}/{record.run_id} reads it")
    return None


# --- what the plan keeps --------------------------------------------------------


@dataclass(slots=True)
class _Keeper:
    """What one storage's steps expect: their runs and the entries they cover.

    ``replacement`` holds the entries of each step and run apart, for their cameras.
    """

    step_id: str
    run_ids: set[str] = field(default_factory=set[str])
    entries: set[Entry] = field(default_factory=set[Entry])
    replacement: Replacement = field(default_factory=Replacement)
    unresolved: str = ""


def _keepers(
    plans: Sequence[Plan], recorded: Mapping[str, str] | None
) -> dict[str, _Keeper]:
    """Every feature storage of *plans*, with the runs their steps expect.

    Unioned per storage, as two steps of one feature with other params share a
    storage, and so do two plans. A step whose run id is unknown keeps its whole
    storage. *recorded* replaces a step's predicted run id with the one its
    attempt recorded.

    Raises:
        ValueError: *recorded* is given with other than one plan, since it is
            keyed by the step ids of one.
    """
    from .plan import step_target

    if recorded is not None and len(plans) != 1:
        raise ValueError(
            f"recorded names the steps of one replacement plan, and "
            f"{len(plans)} were given"
        )
    expected = recorded or {}
    keepers: dict[str, _Keeper] = {}
    for plan in plans:
        for planned in plan.steps:
            if planned.kind != "feature" or not planned.storage_name:
                continue
            keeper = keepers.setdefault(
                planned.storage_name, _Keeper(step_id=planned.step_id)
            )
            run_id = expected.get(planned.step_id) or planned.run_id
            if run_id is None:
                keeper.unresolved = keeper.unresolved or planned.step_id
            else:
                keeper.run_ids.add(run_id)
            target = step_target(planned, plan)
            keeper.entries.update(target)
            keeper.replacement.steps.append((plan, planned.step_id, target))
    return keepers


def _expects(keepers: Mapping[str, _Keeper], record: AnyRecord) -> bool:
    """Whether a replacement expects *record*'s run."""
    return _expects_run(keepers, record.name, record.run_id)


def _expects_run(keepers: Mapping[str, _Keeper], storage: str, run_id: str) -> bool:
    """Whether a replacement expects run *run_id* of *storage*."""
    keeper = keepers.get(storage)
    return keeper is not None and run_id in keeper.run_ids


def _bound_pairs(request: Request | None) -> frozenset[tuple[str, str]]:
    """The ``(storage, run_id)`` pairs that *request* binds."""
    if request is None:
        return frozenset()
    return frozenset((bound.feature, bound.run_id) for bound in request.bind.values())


# --- holds outside the plan ------------------------------------------------------


@dataclass(slots=True)
class _RunLabels:
    """Runs by ``(storage, run_id)`` or, for a pin, by run id, with a request's label."""

    pairs: dict[tuple[str, str], str] = field(
        default_factory=dict[tuple[str, str], str]
    )
    run_ids: dict[str, str] = field(default_factory=dict[str, str])

    def record(
        self,
        request: Request,
        rollup: RequestRollup,
        label: str,
        *,
        skip: Collection[tuple[str, str]] = (),
    ) -> None:
        """Record the runs that *request*'s attempts recorded, its binds and its pins.

        A pin names a run id without its storage, so it is held by run id and
        before any attempt has named it. Run ids leave out the feature, so an
        attempt holds the run of the storage it wrote, and no other.

        Args:
            request: The request.
            rollup: Its attempts.
            label: What names the request in a kept run's detail.
            skip: The ``(storage, run_id)`` pairs left out, the runs a retired
                request wrote.
        """
        for attempt in rollup.steps:
            if attempt.run_id and (attempt.target, attempt.run_id) not in skip:
                _ = self.pairs.setdefault((attempt.target, attempt.run_id), label)
        for bound in request.bind.values():
            if (bound.feature, bound.run_id) not in skip:
                _ = self.pairs.setdefault((bound.feature, bound.run_id), label)
        skipped = {run_id for _, run_id in skip}
        for run_id in request.pins.values():
            if run_id not in skipped:
                _ = self.run_ids.setdefault(run_id, label)

    def get(self, key: tuple[str, str]) -> str:
        """The label of run *key*, or ``""``."""
        return self.pairs.get(key) or self.run_ids.get(key[1]) or ""


@dataclass(slots=True)
class _Holds:
    """What other requests hold, and the first request file that does not read.

    ``uses`` contains the runs of the ended requests of other recipes after their
    hold lapsed, less the runs a retired recipe's requests wrote. ``retired``
    holds those, by ``(storage, run_id)`` with the digest of the retired recipe.
    """

    runs: _RunLabels = field(default_factory=_RunLabels)
    slugs: dict[str, str] = field(default_factory=dict[str, str])
    storages: dict[str, str] = field(default_factory=dict[str, str])
    uses: _RunLabels = field(default_factory=_RunLabels)
    retired: dict[tuple[str, str], str] = field(
        default_factory=dict[tuple[str, str], str]
    )
    unreadable: str = ""


def _request_holds(
    base_dir: Path,
    *,
    now: datetime.datetime,
    hold_hours: float,
    exclude: str,
    planned_digest: str,
    planned_name: str,
    retire: Collection[str] = (),
    retired_before: str = "",
) -> _Holds:
    """What the dataset's other requests hold.

    A running or orphaned request holds the run ids its attempts recorded, its
    binds and the runs its steps' params name outright, whatever its age, and a
    running one also every run of each feature its recipe names. A request that
    has ended holds its recorded runs and binds for *hold_hours* after its last
    attempt wrote a line. After that, they are recorded in ``uses`` when the
    request's recipe is not a version of the planned one (*planned_digest*,
    *planned_name*), or when its recipe does not read. A saved recipe that digests
    to *planned_digest* only under the current canonical form is the planned one.
    Each saved recipe is read once.

    A request of a recipe in *retire* (:func:`~.retirement.retired_digest_of`)
    also records the runs it wrote in ``retired``, once whichever way it is held,
    and before the rules that make a request a version of the planned recipe
    skip it. Once its hold lapsed it leaves ``uses`` without those runs, and keeps
    the runs it found already done and the runs it bound there. A written run
    that a feature attempt outside every request also names is not retired.
    """
    from mosaic.runlog import parse_instant
    from .digest import recipe_digest
    from .request import load_recipe_for_request
    from .retirement import exclusively_written, retired_digest_of, written_runs
    from .rollup import request_rollup
    from .status import request_verdict_of
    from ..refusal import StepRefused
    from .store import RequestUnreadable, load_request, requests_root

    holds = _Holds()
    # Each saved recipe's name and current digest, or None when it does not read.
    saved_recipes: dict[str, tuple[str, str] | None] = {}
    current_digests: dict[str, str | None] = {}
    written: dict[tuple[str, str], str] = {}
    executions: set[str] = set()
    retired_uses: list[tuple[Request, RequestRollup, str]] = []
    root = requests_root(base_dir)
    names = sorted(path.stem for path in root.glob("*.json")) if root.is_dir() else []
    for name in names:
        try:
            request = load_request(base_dir, name)
        except (RequestUnreadable, OSError) as error:
            if name != exclude:
                holds.unreadable = holds.unreadable or str(error)
            continue
        executions.update(request.step_executions.values())
        if name == exclude:
            continue
        rollup = request_rollup(base_dir, request)
        retired_digest = retired_digest_of(
            base_dir, request, retire, current_digests, before=retired_before
        )
        if retired_digest:
            for pair in written_runs(rollup):
                _ = written.setdefault(pair, retired_digest)
        verdict = request_verdict_of(base_dir, rollup, now=now)
        if verdict not in ("running", "orphaned"):
            instants = [
                parse_instant(stamp)
                for stamp in (
                    request.created_at,
                    *(attempt.heartbeat_at for attempt in rollup.steps),
                )
                if stamp
            ]
            last = max((at for at in instants if at is not None), default=None)
            if last is not None and (now - last).total_seconds() > hold_hours * 3600:
                digest = request.recipe_digest
                if digest == planned_digest:
                    continue
                if digest not in saved_recipes:
                    try:
                        loaded = load_recipe_for_request(base_dir, request)
                    except (StepRefused, OSError):
                        saved_recipes[digest] = None
                    else:
                        saved_recipes[digest] = (loaded.name, recipe_digest(loaded))
                saved = saved_recipes[digest]
                if saved is None:
                    label = f"request {name}, whose recipe {digest} does not read,"
                else:
                    other_name, current = saved
                    if current == planned_digest or (
                        planned_name and other_name == planned_name
                    ):
                        continue
                    label = f"recipe {other_name or digest} (request {name})"
                if retired_digest:
                    retired_uses.append((request, rollup, label))
                else:
                    holds.uses.record(request, rollup, label)
                continue
        label = f"request {name} ({verdict})"
        holds.runs.record(request, rollup, label)
        if verdict in ("running", "orphaned"):
            try:
                recipe = load_recipe_for_request(base_dir, request)
            except (StepRefused, OSError) as error:
                # What it may still read is unknown, so it holds every run.
                holds.unreadable = holds.unreadable or f"{label}: {error}"
                continue
            for step in recipe.steps:
                if verdict == "running" and isinstance(step, FeatureStepSpec):
                    _ = holds.slugs.setdefault(_storage_slug_of(step.feature), label)
                # A run its params name outright, which no step of it writes.
                named = _literal_reads(step.params)
                for pair in named.pairs:
                    _ = holds.runs.pairs.setdefault(pair, label)
                for storage in named.storages:
                    _ = holds.storages.setdefault(storage, label)
    if written:
        exclusive = exclusively_written(base_dir, written, executions)
        holds.retired = {
            pair: digest for pair, digest in written.items() if pair in exclusive
        }
    for request, rollup, label in retired_uses:
        holds.uses.record(request, rollup, label, skip=holds.retired.keys())
    return holds


def _whole_plan_hold(
    ds: Dataset, holds: _Holds, manager: str
) -> tuple[str, str] | None:
    """The reason every candidate is kept, or ``None`` when none holds them all.

    A managed dataset holds them all unless *manager* is its ``managed_by``.
    """
    managed_by = ds.manifest.managed_by
    if ds.manifest.is_managed and not (manager and manager == managed_by):
        return (
            "managed_dataset",
            f"the dataset is managed by {managed_by!r}",
        )
    if holds.unreadable:
        return ("request_unreadable", holds.unreadable)
    return None


def _open_attempts(
    base_dir: Path, *, now: datetime.datetime
) -> tuple[dict[tuple[str, str], str], dict[str, str]]:
    """The attempts that may still run: by the run each names, and those naming none.

    An attempt that has not ended is open while its process may still run
    (:func:`_may_still_run`). One that names its run is returned by that run, as
    ``(storage, run_id)``, with its execution id. A feature attempt that names
    none yet is returned by its execution id with the storage it writes, which
    tells what its inputs are: it is resolving them, and may read any run of
    theirs.
    """
    from mosaic.runlog import TERMINAL_STATUSES, list_runs, run_log_dir

    opened: dict[tuple[str, str], str] = {}
    unnamed: dict[str, str] = {}
    for snapshot in list_runs(run_log_dir(base_dir))["items"]:
        if snapshot["status"] in TERMINAL_STATUSES:
            continue
        if not _may_still_run(snapshot, now=now):
            continue
        if snapshot["run_id"]:
            key = (snapshot["target"], snapshot["run_id"])
            _ = opened.setdefault(key, snapshot["execution_id"])
        elif snapshot["kind"] == FEATURE_ATTEMPT_KIND and snapshot["target"]:
            unnamed[snapshot["execution_id"]] = snapshot["target"]
    return opened, unnamed


def _may_still_run(
    snapshot: RunLogSnapshot, *, now: datetime.datetime | None = None
) -> bool:
    """Whether an attempt's process may still run: ``alive``, or ``unknown`` elsewhere."""
    from ..process_liveness import is_local, snapshot_liveness

    liveness = snapshot_liveness(snapshot, now=now)
    return liveness == "alive" or (
        liveness == "unknown" and not is_local(snapshot["host"], snapshot["pid_ns"])
    )


# --- one candidate -----------------------------------------------------------------


def _storage_slug_of(feature: str) -> str:
    """The slug a run's storage name gives for *feature*: a definition's has no digest."""
    return feature.partition("@")[0] if is_definition_slug(feature) else feature


def _first_reason(
    record: AnyRecord,
    *,
    keeper: _Keeper | None,
    bound: frozenset[tuple[str, str]],
    catalog: DeclarationCatalog,
    opened: Mapping[tuple[str, str], str],
    holds: _Holds,
    short: bool,
    fit: FitScope | None,
    cameras: CoveredCameras,
    policy: CleanupPolicy,
    rank: int,
    moment: datetime.datetime,
    global_entry: Entry,
) -> tuple[str, str]:
    """The first rule that keeps *record*, or ``("superseded", "")``.

    *keeper* is ``None`` for a retired run in a storage the plan does not name,
    which has no step to be unresolved and no replacement to cover.
    """
    key = (record.name, record.run_id)
    slug = feature_slug_of(record.name)
    if keeper is not None and keeper.unresolved:
        return (
            "keeper_unresolved",
            f"step {keeper.unresolved!r} has no run id yet, so its storage is kept",
        )
    if key in bound:
        return ("bound", "the request pins it")
    recorded = record.params.definition if record.params is not None else None
    declared = slug if recorded is None else recorded.slug
    declaration = catalog.get(declared)
    if declaration is None:
        return (
            "costly_fit",
            f"{declared} is not in the catalog. Whether it is costly to fit "
            f"again is unknown",
        )
    if declaration.costly_fit:
        return ("costly_fit", f"{declared} is costly to fit again")
    if record.params is None or record.params_state != "present":
        return (
            "params_unknown",
            f"its params.json is {record.params_state}, so it could not be "
            f"computed again",
        )
    if key in opened:
        return ("attempt_open", f"attempt {opened[key]} may still run")
    held = (
        holds.runs.get(key) or holds.slugs.get(slug) or holds.storages.get(record.name)
    )
    if held:
        return ("held_by_request", f"{held} holds it")
    user = holds.uses.get(key)
    if user:
        return ("recipe_uses", f"{user} uses it")
    coverage = (
        _coverage_reason(record, keeper, short, fit, cameras, global_entry)
        if keeper is not None
        else None
    )
    if coverage is not None:
        return coverage
    age = _age_hours(record, moment)
    if age is None or age < policy.min_age_hours:
        shown = "unknown" if age is None else f"{age:.1f} h"
        return ("young", f"its age, {shown}, is under {policy.min_age_hours:g} h")
    if rank < policy.keep_newest:
        return (
            "newest",
            f"it is among the {policy.keep_newest} newest superseded runs",
        )
    return ("superseded", "")


def _coverage_reason(
    record: AnyRecord,
    keeper: _Keeper,
    short: bool,
    fit: FitScope | None,
    cameras: CoveredCameras,
    global_entry: Entry,
) -> tuple[str, str] | None:
    """Keep a run that holds entries, or a fit, its replacement does not.

    An entry of several cameras is compared per camera (:mod:`~.covered_cameras`).
    """
    run = (record.name, record.run_id)
    if short:
        return (
            "wider_coverage",
            "its replacement lost or left out entries in this request",
        )
    params = record.params
    dependent = (fit is not None and fit.scope_dependent) or (
        params is not None and params.scope.scope_dependent
    )
    if dependent:
        if fit is None or fit.entries is None:
            return ("other_fit_scope", "the entries it was fitted over are unknown")
        fitted = {(group, sequence) for group, sequence in fit.entries}
        if not fitted <= keeper.entries:
            outside = len(fitted - keeper.entries)
            return (
                "other_fit_scope",
                f"it was fitted over {outside} entries its replacement does not cover",
            )
        lacking = cameras.lacking(run, fitted, keeper.replacement)
        if lacking:
            return ("other_fit_scope", f"it was fitted over {lacking}")
    held = _entries_of(record) - {global_entry}
    beyond = held - keeper.entries
    if beyond:
        return (
            "wider_coverage",
            f"it holds {len(beyond)} entries its replacement does not",
        )
    lacking = cameras.lacking(run, held, keeper.replacement)
    if lacking:
        return ("wider_coverage", f"it holds {lacking}")
    return None


def _age_hours(record: AnyRecord, moment: datetime.datetime) -> float | None:
    """Hours since *record* finished, or since it started when it did not."""
    from mosaic.runlog import parse_instant

    stamp = parse_instant(record.finished_at or record.started_at)
    if stamp is None:
        return None
    return (moment - stamp).total_seconds() / 3600


def _newest_ranks(candidates: Iterable[AnyRecord]) -> dict[tuple[str, str], int]:
    """Each candidate's rank among its storage's, 0 for the newest."""
    by_storage: dict[str, list[AnyRecord]] = {}
    for record in candidates:
        by_storage.setdefault(record.name, []).append(record)
    ranks: dict[tuple[str, str], int] = {}
    for storage, held in by_storage.items():
        ordered = sorted(
            held,
            key=lambda record: (
                -_timestamp(record.finished_at or record.started_at),
                record.run_id,
            ),
        )
        for rank, record in enumerate(ordered):
            ranks[(storage, record.run_id)] = rank
    return ranks


# --- what the kept runs read -----------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Reads:
    """What one run reads: named runs, every run of a storage, or anything."""

    pairs: frozenset[tuple[str, str]] = frozenset()
    storages: frozenset[str] = frozenset()
    chain: str = ""
    everything: bool = False

    def covers(self, storage: str, run_id: str) -> bool:
        """Whether this run may read run *run_id* of *storage*."""
        return (
            self.everything
            or (storage, run_id) in self.pairs
            or storage in self.storages
            or (bool(self.chain) and storage in self.chain)
        )


def _keep_what_is_read(
    ds: Dataset,
    records: Iterable[AnyRecord],
    decided: dict[tuple[str, str], tuple[str, str]],
    opened: Mapping[tuple[str, str], str],
    unnamed: Mapping[str, str],
    fits: Mapping[tuple[str, str], FitScope | None],
    plans: Sequence[Plan],
) -> None:
    """Keep every removable run that a kept run reads, until nothing changes.

    The readers are every feature run of the dataset that is not removable, the
    run of every attempt that may still run, found by its ``params.json``,
    which an attempt writes once it names its run, an attempt that has not
    named its run yet, read by the storage it writes as a run of unknown params
    is, and every step of *plans*, which reads what its resolved inputs and
    params name. Two plans may each have a step of one id, so the steps are
    readers apart from the runs, and with several plans a step is named with
    the digest of its plan's recipe.
    """
    from ..fit_scope import read_fit_scope

    def plan_of(plan: Plan) -> str:
        if len(plans) == 1:
            return "the plan"
        return f"the plan of recipe {plan.recipe_digest}"

    steps: list[tuple[tuple[str, str], _Reads]] = [
        (
            (f"step {planned.step_id!r} of {plan_of(plan)}", ""),
            _literal_reads(
                {
                    **{
                        f"inputs[{i}]": item
                        for i, item in enumerate(planned.spec.inputs)
                    },
                    **planned.spec.params,
                }
            ),
        )
        for plan in plans
        for planned in plan.steps
    ]
    readers: dict[tuple[str, str], _Reads] = {}
    for record in records:
        key = (record.name, record.run_id)
        fit = (
            fits[key]
            if key in fits
            else read_fit_scope(record.run_root)
            if record.run_root is not None
            else None
        )
        readers[key] = _reads_of(record.name, record.params, fit)
    for execution_id, storage in unnamed.items():
        readers[(f"attempt {execution_id}, which has not named its run,", "")] = (
            _reads_of(storage, None, None)
        )
    features = ds.get_root("features")
    for key in opened:
        reads = _attempt_reads(features, *key)
        if reads is not None:
            readers[key] = reads

    changed = True
    while changed:
        changed = False
        removable = [
            key for key, (reason, _) in decided.items() if reason == "superseded"
        ]
        for reader, reads in (*steps, *readers.items()):
            if decided.get(reader, ("kept", ""))[0] == "superseded":
                continue
            for key in removable:
                if decided[key][0] == "superseded" and reads.covers(*key):
                    name = f"run {reader[0]}/{reader[1]}" if reader[1] else reader[0]
                    decided[key] = ("read_by", f"{name} reads it")
                    changed = True


def _attempt_reads(features: Path, storage: str, run_id: str) -> _Reads | None:
    """What run *run_id* of *storage*, which an open attempt writes, reads.

    ``None`` when the run has no ``params.json`` yet, as an attempt that has named
    its run and not written it.
    """
    from ..fit_scope import read_fit_scope
    from ..inventory.params import read_run_params

    run_root = features / storage / run_id
    read = read_run_params(run_root)
    if not storage or read.state == "absent":
        return None
    return _reads_of(storage, read.params, read_fit_scope(run_root))


def _reads_of(storage: str, params: RunParams | None, fit: FitScope | None) -> _Reads:
    """What the run of *storage* with *params* and *fit* reads.

    A run whose params are known reads what its ``_resolved`` block names, or,
    for a file older than that block, the runs its ``_inputs`` and top-level
    ``_params`` name. A reference recorded without a run id reads every run of
    its storage. A run whose params are unknown reads every storage its own
    storage name was derived from. It reads everything when its feature takes a
    run through a params field, or when its storage name contains
    :data:`~mosaic.core.pipeline.storage_names.SHORTENED_MARKER`, because an abbreviated
    name does not list its inputs. The marker also appears in a name that reads
    a shortened storage, and such a run is treated the same way. An attempt
    that has not named its run is read by this rule as well. A cleanup during
    an attempt on a shortened storage keeps every superseded run.
    """
    via: frozenset[tuple[str, str]] = (
        frozenset((ref.feature, ref.run_id) for ref in fit.via) if fit else frozenset()
    )
    if params is None:
        _, _, chain = storage.partition(_FROM)
        return _Reads(
            pairs=via,
            chain=chain,
            everything=_takes_a_run_through_params(feature_slug_of(storage))
            or SHORTENED_MARKER in chain,
        )
    pairs, storages = params.upstream_references()
    return _Reads(pairs=via | pairs, storages=storages)


def _takes_a_run_through_params(slug: str) -> bool:
    """Whether feature *slug* declares a params field that may name another run.

    A run of unknown params has no recorded definition. A definition's slug therefore
    answers for every version of it that the ambient scope holds, from the sidecars,
    because the run may be any of them. A version that cannot be read counts as
    declaring one, and so does a definition of which the scope holds no version.
    """
    from .resolve import run_reference_fields

    slugs = scope_version_slugs(slug) if is_definition_slug(slug) else [slug]
    if not slugs:
        return True
    try:
        return any(run_reference_fields(each) for each in slugs)
    except ClassifiedError:
        # A version whose files cannot be read may declare any field.
        return True


def _literal_reads(values: Mapping[str, object]) -> _Reads:
    """What the ``{feature, run_id}`` references among *values* read.

    Read among *values* themselves and among the values of each one that is a
    mapping, as a mapping of camera to run is, whatever the type of its field. A
    reference without a run id reads every run of its storage, as it resolves
    to whichever run is current when its step runs.
    """
    from ..inventory.params import named_references

    pairs: set[tuple[str, str]] = set()
    storages: set[str] = set()
    for each in (values, *filter(is_str_mapping, values.values())):
        named_pairs, named_storages = named_references(each)
        pairs |= named_pairs
        storages |= named_storages
    return _Reads(pairs=frozenset(pairs), storages=frozenset(storages))


# --- helpers -------------------------------------------------------------------


def _entries_of(record: AnyRecord) -> set[Entry]:
    """The ``(group, sequence)`` entries a feature run's index rows name."""
    return {
        (row[0], row[1])
        for row in record.rows
        if isinstance(row, tuple) and len(row) == 2
    }


def _timestamp(stamp: str) -> float:
    """*stamp* as seconds since the epoch, 0 when it does not parse."""
    from mosaic.runlog import parse_instant

    moment = parse_instant(stamp) if stamp else None
    return moment.timestamp() if moment is not None else 0.0


def _reason(reason: str) -> KeptReason | Literal["superseded"]:
    """*reason*, narrowed to the reasons this module writes."""
    for known in _REASONS:
        if known == reason:
            return known
    raise ValueError(f"unknown cleanup reason {reason!r}")


_REASONS: Final[tuple[KeptReason | Literal["superseded"], ...]] = (
    "superseded",
    "keeper",
    "keeper_unresolved",
    "managed_dataset",
    "request_unreadable",
    "bound",
    "costly_fit",
    "params_unknown",
    "attempt_open",
    "held_by_request",
    "recipe_uses",
    "wider_coverage",
    "other_fit_scope",
    "young",
    "newest",
    "read_by",
    "absent",
    "no_longer_candidate",
)

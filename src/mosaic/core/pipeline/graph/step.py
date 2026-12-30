"""Running one step of one request, wherever the process came from.

The unit of work. A queue gives it a whole process; the sequential runner calls
it in a loop; a shell script or a job array does the same with nothing else
installed. All three take this path, so the preflight and the failure record are
not features of one of them.

**A step re-plans itself at its own start.** The identity resolved at submit
drives the preview, the estimate and the decision to enqueue, and it is never
load-bearing here: a wrong prediction makes the preview wrong and costs nothing
else. What governs is what this step resolves once it has what the plan lacked --
which, for a ``scope_dependent`` step, is which entries actually completed.

**It pins its parents from their run-logs rather than by name.** Resolving an
input by *feature name* falls through to the latest-run rule, which is wall
clock, so two requests on one dataset running one feature with different params
would cross-bind. The request says which attempt each parent is, and that
attempt's run-log says what it produced.

**Only feature parents are pinned, and the asymmetry is not an omission.** An
op's identity is a function of its params, and the plan hands execution those
same params, so the two cannot differ. What an op parent *is* checked for is the
tracks variant it produced, which is a different identifier from its run id.

**A step does not enqueue its successors.** A worker dying between finishing and
enqueueing would stall the graph permanently, a diamond join would need whichever
worker finishes last to notice, and every worker would need the whole recipe and
the inventory. Reading its own parents and re-planning *itself* is bounded, needs
no graph-wide view, and creates nothing.
"""

from __future__ import annotations

import socket
import warnings
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal

from mosaic.core.entry import entry_token
from mosaic.core.helpers import make_entry_key
from mosaic.core.scope import Scope
from mosaic.runlog import (
    DroppedEntry,
    ExcludedEntry,
    JsonlRunLog,
    ProbeRecord,
    is_probe_batch_of,
    is_work_round_of,
    read_entry_error_keys,
    read_run,
    record_exited_attempt,
    run_log_dir,
    run_log_path,
)

from ..entry_claim import RunRootHeld
from ..index import DriftReads, feature_rows, feature_run_roots
from ..input_size import by_rows
from ..inventory.cache import InventoryCache
from ..manifest import run_without_rows, runs_without_rows
from ..convert_ops import ConvertTracksOp
from ..inventory.model import (
    ArtifactRef,
    DatasetInventory,
    FeatureRunRef,
    MediaVariantRef,
)
from ..job import (
    Cancelled,
    entries_excluded_for_job,
    empty_loads_for_job,
    parents_dropped_for_job,
)
from ..ops import ScopeRefused, run_op
from ..parent_commits import after_batches_from_environment, await_parent_batches
from ..parquet_reader import output_n_rows
from ..parallelism import (
    DEFAULT_ADMISSION_MARGIN,
    ParallelSettings,
    effective_parallel,
    process_capable,
)
from ..definitions.scope import definition_scope
from ..definitions.store import is_definition_slug
from ..refusal import Refusal, RefusalReason, StepRefused
from ..types import ArtifactSpec, DefinitionModel, Result
from ..run import ApplyPhase, build_output_path, run_feature
from ..visibility import directory_changes_allowed
from .cameras import RecordedExpansionUnreadable, request_recipe
from .claims import FileFailureStore
from ..gpu_lease import leased_card
from .input_size import step_entry_sizes
from .model import COMPLETE_STATUSES, FeatureStepSpec
from .output_check import asked_with_failing, step_failing_entries
from .plan import (
    Plan,
    PlannedStep,
    conversion_view,
    coverage_against,
    in_expansion,
    is_stalled,
    request_expansion,
    step_target,
    plan_pipeline,
)
from .step_ids import id_is_named
from .step_preflight import (
    EarlierResultKept,
    named_entries,
    refuse_emptied_parent,
    refuse_unresolved_parents,
    RecipeRefusedAtStep,
    labels_variant_refusal,
    parents_dropped_in_scope,
    preflight,
    recipe_invalid_refusal,
    refuse_mixed_reads,
    refuse_mixed_schemas,
)
from .parents import pinned_parents
from .quarantine import narrow_by_quarantine
from .request import load_recipe_for_request
from .topo import unread_steps
from .resolve import (
    StepSpec,
    build_step_feature,
    build_step_op_params,
    declaration_catalog,
    declared_version,
    named_views,
    unavailable_tool,
    views_params,
)
from .validate import RecipeInvalid
from .subset import (
    MAX_PROBE_ENTRIES,
    PROBE_THREAD_ENTRIES,
    PROBE_WORKERS,
    NamedSubset,
    ProbeSubset,
)

if TYPE_CHECKING:
    from collections.abc import Collection, Generator, Iterable, Mapping, Sequence
    from collections.abc import Set as AbstractSet

    from mosaic.core.dataset import Dataset
    from mosaic.core.entry import Entry
    from mosaic.core.json_value import JsonValue

    from ..job import CancelToken
    from ..label_series import LabelRevisionRef
    from ..inventory.params import InputSource
    from ..types.feature import Feature
    from .compatibility import DeclarationCatalog
    from .failures import Exclusions, FailureStore
    from .model import Recipe, Request, Step
    from .subset import StepSubset

__all__ = [
    "STEP_RUN_KIND",
    "SettleDeclineReason",
    "SettleDeclined",
    "StepOutcome",
    "execute_step",
    "record_step_ended",
]

STEP_RUN_KIND: Final = "pipeline-step"
"""What a refusal records as its ``kind`` in the run-log.

A refusal runs neither a feature nor an op -- that is the point of it -- and some
refusals happen before the recipe that would say which is even readable. Naming
it for what it is beats guessing one of the two.
"""


class EarlierResultWarning(UserWarning):
    """A step went on with results that it could not compute from its inputs."""


@dataclass(frozen=True, slots=True)
class StepOutcome:
    """What happened to one step of one request.

    Attributes:
        step_id: The step in the recipe.
        kind: Whether it ran a feature or an op.
        run_id: What the run is called, as *execution* recorded it -- the value
            that governs, and which a step whose identity was deferred has for
            the first time here.
        state: ``ran`` if work happened, ``cached`` if the artifact already
            answered for the whole scope, ``stalled`` if it exited clean and
            produced nothing new, ``bound`` if the request binds it to a run,
            which it then is, ``unread`` if no step that runs reads it, so that
            it is settled without computing.
        planned_run_id: What the plan said it would be called, or ``None`` where
            nothing could say. Kept beside the recorded one so a divergence is
            visible rather than inferred.
        execution_id: Which attempt this was, so the artifact joins back to its
            run-log with no control plane in the way.
        failed_entries: The entities this attempt lost, by entry key.
        covered: How much of the target this step's artifact answers for, after.
        target: How much was wanted.
        subset: ``probe`` or ``named`` for an attempt that ran some entries of
            the step under an execution id of its own, ``""`` for the step's own
            attempt.
        entries_asked: The entries the attempt asked its run for, a probe's
            largest first, otherwise in ``(group, sequence)`` order. Empty for an
            attempt that ran nothing, and for an op step that takes no entries.
        stale_entries: The entries an input holds no rows for that keep an earlier
            result, sorted. The state is then ``stalled``. Only a request that
            allows partial input, and a subset, return them. Any other attempt
            raises :class:`~.step_preflight.EarlierResultKept`.
    """

    step_id: str
    kind: Literal["feature", "op"]
    run_id: str
    state: Literal["ran", "cached", "stalled", "bound", "unread"]
    planned_run_id: str | None = None
    execution_id: str = ""
    failed_entries: tuple[str, ...] = ()
    covered: int = 0
    target: int = 0
    subset: Literal["", "probe", "named"] = ""
    entries_asked: tuple[Entry, ...] = ()
    stale_entries: tuple[Entry, ...] = ()

    @property
    def diverged(self) -> bool:
        """Did execution record something other than what was resolved?"""
        return self.planned_run_id is not None and self.planned_run_id != self.run_id


type SubsetRefusedCause = Literal[
    "op_step", "stand_in", "unread", "refit", "scope_dependent", "outside_target"
]
"""Why a subset of a step is refused (``subset_refused``), as its ``cause``."""


type SettleDeclineReason = Literal["would_compute", "refused"]
"""Why a settle-only attempt records nothing.

``would_compute`` is a step that is neither bound nor complete, so an ordinary
attempt has work to do. ``refused`` is a step that an ordinary attempt refuses.
"""


class SettleDeclined(Exception):
    """A settle-only attempt that records nothing, and says why.

    Not a :class:`~mosaic.core.pipeline.refusal.Refusal`: nothing is recorded for
    it, and the ordinary attempt that follows meets the refusal and records it. A
    ``refused`` decline is raised from the refusal it replaces.

    Attributes:
        step_id: The step that was to settle.
        reason: Why nothing was recorded.
        refusal: The reason of the refusal that a ``refused`` decline replaces,
            else ``""``.
    """

    def __init__(
        self,
        step_id: str,
        reason: SettleDeclineReason,
        *,
        refusal: RefusalReason | Literal[""] = "",
    ) -> None:
        detail = f" ({refusal})" if refusal else ""
        super().__init__(f"step {step_id!r} does not settle: {reason}{detail}")
        self.step_id: str = step_id
        self.reason: SettleDeclineReason = reason
        self.refusal: RefusalReason | Literal[""] = refusal


def execute_step(
    ds: Dataset,
    request: Request,
    step_id: str,
    *,
    execution_id: str = "",
    overwrite: bool = False,
    refit: bool = False,
    store: FailureStore | None = None,
    inventory: InventoryCache | None = None,
    catalog: DeclarationCatalog | None = None,
    owner: str = "",
    cancel_token: CancelToken | None = None,
    parallel: ParallelSettings | None = None,
    subset: StepSubset | None = None,
    settle_only: bool = False,
) -> StepOutcome:
    """Run one step of *request* against *ds*, and say what it did.

    Args:
        ds: The dataset. Also where the recipe, the run-logs and the failure
            records are read from.
        request: The submission this step belongs to.
        step_id: Which step to run.
        execution_id: This attempt's id. Empty takes the one the request assigned.
        overwrite: Recompute even where a cached run exists.
        refit: Fit a fitting step again under its run id, even where its run
            is complete, and compute the entries it is asked for from the new
            fit (``run_feature``). A step that applies a model computes as
            without it, and a bound or pinned step is served. A step that
            ``request.refit`` names runs with it whatever its caller passes,
            so a driver that builds its own command line fits it too. A
            settle given it raises, and a settle of a named step that has
            not fitted again under this attempt is declined.
        store: Where failures are recorded. A dataset-backed one is built when
            none is given.
        inventory: A held inventory, revalidated on every planning call.
        catalog: The declarations to resolve against.
        owner: Recorded on the attempt.
        cancel_token: Cooperative cancellation, so a signal reaches the work
            rather than only the process around it.
        parallel: How many entries a step computes at once, and how. ``None``
            computes them in turn. The setting belongs to the machine and not to
            the recipe, so it changes neither a step's identity nor its outputs.
            A feature or an op that is not parallelizable ignores it.
        subset: Run only some of the step's entries, under *execution_id*, which
            must not be the attempt the request assigned the step. A probe
            computes the largest ``count`` entries of this attempt, by input
            rows, in :data:`~.subset.PROBE_WORKERS` threads behind the admission
            gate; *parallel* does not apply to it. Of a feature that may run in
            worker processes it computes :data:`~.subset.MAX_PROBE_ENTRIES`
            entries in two phases, the largest
            :data:`~.subset.PROBE_THREAD_ENTRIES` in threads and the rest as a
            pair of worker processes, which write their own levels. Of any other
            feature it computes at most :data:`~.subset.PROBE_THREAD_ENTRIES`,
            and measures one process worker where the feature may run in them.
            A named subset computes its entries with *parallel*. The step's
            status reads only its own attempt, which afterward computes the rest
            and serves the subset's entries from the cache.
        settle_only: Record the step only when it needs no work: the request binds
            it, no step that runs reads it, or its plan reads complete. It then
            writes the run-log an ordinary attempt writes for each, under the
            step's own execution id. Any other step is declined before anything
            is written, apart from the temporary files that a long wait for a
            parent creates and removes
            (:func:`~mosaic.core.pipeline.visibility.directory_changes_allowed`),
            so this never computes: it reaches no preflight, quarantine
            narrowing or run. A tool that the catalog lacks does not
            stop a settle, since no tool runs, and a cancelled *cancel_token*
            stops it before the record is written. A step that only quarantine
            narrowing under ``allow_partial`` would leave complete is declined.

    A step that *request* binds to a run is never executed: it is planned, so
    that a bind it could not have written is refused as at submission, and is
    recorded as a cache hit of the pinned run, with the outcome ``bound``. The
    drivers call this for it in their own process.

    A step that no step which runs reads, because every step below it is bound or
    itself unread, is settled the same way and computes nothing: its outcome is
    ``unread`` and its run-log records a finished cache hit with no run id.

    The step plans in a ``load=False`` definition scope of *ds* with the
    request's ``definitions`` as its pins, nested in its caller's scope: a
    ``def:`` step runs the version the request recorded, whatever version is
    current now. Only the run of a ``def:`` step loads code, its own definition's,
    so a step imports no other definition of its recipe.

    Returns:
        What this step did, and what it recorded doing it under.

    Raises:
        ValueError: *subset* is given and the attempt is the one the request
            assigned the step, or *settle_only* is given with a *subset*, with
            *overwrite*, with *refit*, or with an *execution_id* other than the
            one the request assigned the step. Nothing is recorded.
        SettleDeclined: *settle_only* is given and the step is not bound or
            complete (``would_compute``), or an ordinary attempt would refuse it
            (``refused``, naming the refusal). Nothing is recorded.
        Cancelled: *settle_only* is given and *cancel_token* is cancelled before
            the record is written. Nothing is recorded.
        StepRefused: The step declined to run, naming why. Its ``error_json`` has
            already been written to this attempt's run-log. A subset of a
            ``scope_dependent``, op, bound or pinned step, of a step the request
            asks to fit again (``Request.refit``), or one naming an entry
            outside the step's target, is refused as ``subset_refused``. A
            :class:`~.step_preflight.RecipeRefusedAtStep` is this dataset refusing the
            step as a plan of the recipe reports it; a problem at another step
            does not refuse this one. A recipe that no longer validates is refused
            as ``recipe_invalid``.
    """
    with definition_scope(ds, load=False, pins=request.definitions):
        attempt = execution_id or request.execution_of(step_id)
        if settle_only:
            _check_settle_arguments(
                step_id,
                request,
                attempt=attempt,
                overwrite=overwrite,
                refit=refit,
                subset=subset,
            )
        # After the settle check, which refuses only a refit its caller asked
        # for. A settle of a step the request names is declined by its plan.
        refit = refit or id_is_named(request.refit, step_id)
        if subset is not None and attempt == request.execution_of(step_id):
            # Refused before anything is written: that run-log is the step's status,
            # and a subset recorded there would read as the step having ended.
            raise ValueError(
                f"a {subset.kind} of step {step_id!r} runs under an execution id of "
                f"its own, not {attempt!r}, the attempt the request assigned the step"
            )
        failures = FileFailureStore(ds.base_dir) if store is None else store
        try:
            return _execute(
                ds,
                request,
                step_id,
                attempt=attempt,
                overwrite=overwrite,
                refit=refit,
                store=failures,
                inventory=inventory,
                catalog=catalog,
                owner=owner,
                cancel_token=cancel_token,
                parallel=parallel,
                subset=subset,
                settle_only=settle_only,
            )
        except EarlierResultKept:
            # Raised inside the attempt, which has recorded it.
            raise
        except StepRefused as refusal:
            # Written here because nothing else will: a refusal happens before
            # ``run_feature`` opens the run-log it would otherwise own, and the queue
            # releases a child on its parent's terminal record. A refusal with no
            # record is a step that reads as still running forever.
            _record_terminal(
                ds,
                attempt,
                kind=STEP_RUN_KIND,
                target=step_id,
                owner=owner,
                error_json=refusal.error_json(),
                gpu_card=leased_card(),
            )
            raise


def _check_settle_arguments(
    step_id: str,
    request: Request,
    *,
    attempt: str,
    overwrite: bool,
    refit: bool,
    subset: StepSubset | None,
) -> None:
    """Refuse the arguments that a settle-only attempt cannot honor.

    Raises:
        ValueError: A subset, overwrite or refit is asked for, or the attempt is
            not the one the request assigned the step.
    """
    if subset is not None:
        raise ValueError(f"a settle of step {step_id!r} runs no {subset.kind} subset")
    if overwrite:
        raise ValueError(
            f"a settle of step {step_id!r} does not overwrite: it records a step "
            f"that needs no work"
        )
    if refit:
        raise ValueError(
            f"a settle of step {step_id!r} does not refit: it records a step "
            f"that needs no work"
        )
    own = request.execution_of(step_id)
    if attempt != own:
        raise ValueError(
            f"a settle of step {step_id!r} records under the step's own execution "
            f"id {own!r}, not {attempt!r}"
        )


def _execute(
    ds: Dataset,
    request: Request,
    step_id: str,
    *,
    attempt: str,
    overwrite: bool,
    refit: bool,
    store: FailureStore,
    inventory: InventoryCache | None,
    catalog: DeclarationCatalog | None,
    owner: str,
    cancel_token: CancelToken | None,
    parallel: ParallelSettings | None,
    subset: StepSubset | None,
    settle_only: bool,
) -> StepOutcome:
    """The body, with every refusal free to propagate to its recorder.

    A refusal that comes before the attempt is handed to ``run_op`` or
    ``run_feature`` is recorded here, because no run-log is open for it. One
    raised inside them is recorded by the job context of the attempt, and a second
    record would append another ``started`` and ``failed`` to the same file.

    A settle-only attempt records no refusal: it becomes a :class:`SettleDeclined`,
    and the ordinary attempt that follows meets the refusal and records it.
    """
    try:
        # The waits for the parents run before the step's attempt opens.
        with directory_changes_allowed(ds.base_dir):
            ready = _before_run(
                ds,
                request,
                step_id,
                attempt=attempt,
                overwrite=overwrite,
                refit=refit,
                store=store,
                inventory=inventory,
                catalog=catalog,
                owner=owner,
                subset=subset,
                settle_only=settle_only,
                cancel_token=cancel_token,
            )
    except Refusal as refusal:
        if settle_only:
            raise SettleDeclined(
                step_id, "refused", refusal=refusal.reason
            ) from refusal
        if isinstance(refusal, StepRefused):
            # Recorded by execute_step.
            raise
        _record_terminal(
            ds,
            attempt,
            kind=STEP_RUN_KIND,
            target=step_id,
            owner=owner,
            error_json=refusal.error_json(step_id),
        )
        raise
    if isinstance(ready, StepOutcome):
        return ready
    is_probe = isinstance(subset, ProbeSubset)
    # The entries whose load the attempt reports gave no rows.
    rowless: set[Entry] = set()
    reports = _rowless_reports.get()
    with runs_without_rows(
        _reported_runs_without_rows(ds, ready.plan, ready.planned, reports)
    ):
        outcome = _run(
            ds,
            ready.planned,
            ready.asked,
            # A subset asks for some entries, whatever the plan narrowed.
            asks_every_entry=(
                subset is None and asks_every_entry(ready.planned, ready.plan)
            ),
            tag_revision=ready.plan.tags_read,
            scoring_revisions=ready.plan.scorings_read,
            attempt=attempt,
            overwrite=overwrite,
            refit=refit,
            store=store,
            owner=owner,
            cancel_token=cancel_token,
            parallel=_PROBE_PARALLEL if is_probe else parallel,
            measure_worker_base=is_probe,
            probe=ready.probe,
            process_pair=(
                is_probe
                and ready.process_capable
                and len(ready.asked) == MAX_PROBE_ENTRIES
            ),
            parents_dropped=ready.parents_dropped,
            entries_excluded=ready.entries_excluded,
            # A subset leaves the refusal to the step's own attempt.
            refuse_kept_over=None
            if subset is not None or request.allow_partial
            else len(step_target(ready.planned, ready.plan)),
            rowless=rowless,
        )
    if reports is not None:
        if not ready.planned.scope_dependent:
            rowless |= _reported_above(ds, ready, reports)
        reports[step_id] = frozenset(rowless)
    outcome = replace(
        outcome,
        subset="" if ready.probe is None else ready.probe.kind,
        entries_asked=ready.asked,
    )
    measured = _measured(ds, ready, outcome, rowless)
    if measured.stale_entries and subset is None:
        _warn_earlier_results(step_id, measured.stale_entries)
    return measured


_rowless_reports: ContextVar[dict[str, frozenset[Entry]] | None] = ContextVar(
    "rowless_reports", default=None
)
"""Per step id, the entries its attempt reported as having no rows to compute."""


@contextmanager
def rowless_reports() -> Generator[None]:
    """Carry what each step reports as rowless to the steps run after it.

    A step that a process runs alone, as a queued one is, knows only its own.
    """
    token = _rowless_reports.set({})
    try:
        yield
    finally:
        _rowless_reports.reset(token)


def _view_runs(spec: StepSpec) -> list[tuple[str, str]]:
    """The run of each view of *spec* that reads a run, as ``(storage, run_id)``."""
    return [
        view
        for value in views_params("feature", spec.feature, spec.params).values()
        for view in named_views(value).values()
        if isinstance(view, tuple)
    ]


def _reported_above(
    ds: Dataset, ready: _Ready, reports: Mapping[str, frozenset[Entry]]
) -> set[Entry]:
    """The entries that the steps above leave this one no rows of.

    Each input that the step reads entry by entry has either reported the entry
    or holds zero rows of it, and at least one reported it. Such an entry is
    missing from the step for the reason it is missing above.
    """
    spec = ready.planned.spec
    reads = DriftReads(ds)
    view_runs: list[JsonValue] = [
        {"feature": storage, "run_id": run_id} for storage, run_id in _view_runs(spec)
    ]
    variants = {spec.tracks_run_id} if spec.tracks_run_id else set[str]()
    parents = [ready.plan.step(parent) for parent in ready.planned.data_parents]
    sources: list[tuple[set[Entry], InputSource]] = []
    for read in (*spec.inputs, *view_runs):
        if not isinstance(read, dict):
            sources.append((set(), "tracks"))
            continue
        storage, run_id = str(read.get("feature", "")), str(read.get("run_id", ""))
        reported: set[Entry] = set()
        for parent in parents:
            if (parent.storage_name, parent.run_id) == (storage, run_id):
                reported |= reports.get(parent.step_id, frozenset())
        sources.append((reported, (storage, run_id)))
    return {
        entry
        for entry in step_target(ready.planned, ready.plan)
        if any(entry in reported for reported, _ in sources)
        and all(
            entry in reported or reads.inputs_hold_no_rows([source], variants, entry)
            for reported, source in sources
        )
    }


def _reported_runs_without_rows(
    ds: Dataset,
    plan: Plan,
    planned: PlannedStep,
    reports: Mapping[str, frozenset[Entry]] | None,
) -> set[tuple[str, str]]:
    """The runs *planned* reads whose attempt reported no rows for any entry."""
    found: set[tuple[str, str]] = set()
    for parent_id in planned.data_parents:
        parent = plan.step(parent_id)
        reported = None if reports is None else reports.get(parent_id)
        if (
            parent.run_id is not None
            and reported
            and step_target(parent, plan) <= reported
            and feature_rows(ds, parent.storage_name, run_id=parent.run_id).empty
        ):
            found.add((parent.storage_name, parent.run_id))
    return found


def _runs_looked_up_by_entry(
    ds: Dataset, planned: PlannedStep
) -> set[tuple[str, str | None]]:
    """The runs whose rows a params reference of *planned* reads entry by entry.

    A pair filter and a plain :class:`~..types.Result` look their run up by
    entry. An artifact and a fitted model are read from the run root, whatever
    rows the run holds.
    """
    with definition_scope(ds, load=is_definition_slug(planned.spec.feature)):
        params = build_step_feature(planned.spec).params
    found: set[tuple[str, str | None]] = set()
    for name in type(params).model_fields:
        match getattr(params, name):
            case ArtifactSpec() | DefinitionModel():
                continue
            case Result(feature=str(feature), run_id=run_id):
                found.add((feature, run_id))
            case _:
                pass
    return found


def _refuse_unread_runs(ds: Dataset, plan: Plan, planned: PlannedStep) -> None:
    """Refuse a step that reads the rows of a run which holds nothing to read.

    A step over the whole scope is refused by :func:`~.step_preflight.preflight`.
    One that computes each entry from itself alone is refused here. An input whose
    run the attempts of this process reported without rows is not, since it reads
    as holding no entry. A params lookup has no such reading.

    Raises:
        StepRefused: ``upstream_empty``. A run whose rows the step reads ran and
            holds no row and no output (:func:`~..manifest.run_without_rows`).
    """
    if planned.kind != "feature":
        return
    reported = _reported_runs_without_rows(ds, plan, planned, _rowless_reports.get())
    inputs = {
        (str(read.get("feature", "")), str(read.get("run_id", "")))
        for read in planned.spec.inputs
        if isinstance(read, dict)
    }
    # The run of each view is read as the run of an input is.
    inputs.update(_view_runs(planned.spec))
    for parent_id in planned.data_parents:
        parent = plan.step(parent_id)
        if parent.kind != "feature" or parent.run_id is None:
            continue
        run = (parent.storage_name, parent.run_id)
        refusal = run_without_rows(ds, parent.storage_name, parent.run_id)
        if refusal is None:
            continue
        if (run in inputs and run not in reported) or (
            run in _runs_looked_up_by_entry(ds, planned)
        ):
            raise StepRefused(
                "upstream_empty",
                planned.step_id,
                f"step {parent_id!r} holds nothing for step {planned.step_id!r} "
                f"to read: {refusal}.",
                {"parent": parent_id, "target": len(step_target(parent, plan))},
            )


def _warn_earlier_results(step_id: str, kept: Sequence[Entry]) -> None:
    """Warn that step *step_id* went on with the earlier results of *kept*."""
    counted = f"{len(kept)} entries" if len(kept) != 1 else "1 entry"
    message = (
        f"step {step_id!r} could not compute {counted} again, since an input holds "
        f"no rows for them: {named_entries(kept)}. Their earlier results are still "
        f"in place, and later steps read them."
    )
    warnings.warn(message, EarlierResultWarning, stacklevel=2)


_PROBE_PARALLEL: Final = ParallelSettings(
    workers=PROBE_WORKERS, mode="thread", admission_margin=DEFAULT_ADMISSION_MARGIN
)
"""How a probe computes its entries: the first alone, then two at once in threads.

Behind the admission gate, which has no estimate before the first entry ends.
"""

_PROBE_PROCESS_PARALLEL: Final = ParallelSettings(
    workers=PROBE_WORKERS, mode="process", admission_margin=0
)
"""How a probe computes the last two of its five entries: two worker processes.

With no gate, both are admitted at once and the second loads right after the first,
so the process phase also reports a short level 1.
"""


@dataclass(frozen=True, slots=True)
class _Ready:
    """A step that passed every check before its run, and what the run needs.

    Attributes:
        plan: The step's graph, resolved against the dataset.
        planned: The step in *plan*.
        asked: The entries this attempt computes.
        held: The inventory the plan was resolved against.
        probe: The record of a subset attempt, ``None`` for the step's own.
        process_capable: Whether a probe's feature may compute in worker
            processes. ``False`` for any other attempt.
        parents_dropped: The entries of the step's target that its parents' commits
            report as dropped and that the request lets the step run without. The
            attempt records them.
        entries_excluded: The entries that the step's own attempt records that it is
            computed without (:func:`_entries_excluded`). Empty for a subset.
        cameras_held: The cameras of the step's target that its media variant held
            before the attempt, 0 for any other step.
    """

    plan: Plan
    planned: PlannedStep
    asked: tuple[Entry, ...]
    held: InventoryCache
    probe: ProbeRecord | None = None
    process_capable: bool = False
    parents_dropped: tuple[DroppedEntry, ...] = ()
    entries_excluded: tuple[ExcludedEntry, ...] = ()
    cameras_held: int = 0


def _await_parents(
    ds: Dataset, step_id: str, attempt: str, scope: Scope
) -> tuple[DroppedEntry, ...]:
    """Wait for the commits *attempt* follows, and return what its parents dropped.

    A sized step's own attempt follows the batches of its probes and its work rounds
    (:func:`~mosaic.runlog.probe_batch`, :func:`~mosaic.runlog.work_round_batch`) as
    well as its parents'. It waits for those commits and verifies their generations,
    and leaves their entries out of what it returns: they are its own work, which the
    rounds' recount already planned again.
    """
    batches = after_batches_from_environment()
    own = tuple(name for name in batches if _is_own_work(name, attempt))
    _ = await_parent_batches(ds, own, step_id=step_id, accounting=False)
    return await_parent_batches(
        ds,
        tuple(name for name in batches if name not in own),
        step_id=step_id,
        scope=scope,
    )


def _is_own_work(batch: str, attempt: str) -> bool:
    """Whether *batch* is a probe or a work round of the step that *attempt* runs."""
    return is_work_round_of(batch, attempt) or is_probe_batch_of(batch, attempt)


def _before_run(
    ds: Dataset,
    request: Request,
    step_id: str,
    *,
    attempt: str,
    overwrite: bool,
    refit: bool,
    store: FailureStore,
    inventory: InventoryCache | None,
    catalog: DeclarationCatalog | None,
    owner: str,
    subset: StepSubset | None,
    settle_only: bool,
    cancel_token: CancelToken | None,
) -> StepOutcome | _Ready:
    """Check the step and plan it, or answer it from what is on disk.

    A subset is checked right after the plan and before a bound or complete step
    is answered, so a refused subset is never recorded as a bound or cached
    attempt under its own execution id.

    The step first waits for the commits of the batches that ``MOSAIC_AFTER_BATCHES``
    names and verifies the generations they reached, so it plans over its parents'
    committed rows. The entries those commits dropped reach the preflight as its
    parents' failed entries.

    A settle-only attempt skips the tool check, since no tool runs for a bound or
    cached answer, and answers only those two. It checks *cancel_token* right
    before the record, and raises :class:`SettleDeclined` for a plan that reads
    otherwise, before the preflight.

    Returns:
        The outcome of a step that needs no run, else what its run needs. A
        settle-only attempt never returns what a run needs.

    Raises:
        SettleDeclined: A settle-only attempt on a step that is neither bound nor
            complete.
        Cancelled: A settle-only attempt with a cancelled *cancel_token*.
        StepRefused: ``parent_uncommitted``, for a parent's commit that did not
            finish or whose generation is not visible here.
    """
    parents_failed = _await_parents(ds, step_id, attempt, request.scope)
    document = load_recipe_for_request(ds.base_dir, request)
    try:
        recipe = request_recipe(document, request, catalog=catalog)
    except RecordedExpansionUnreadable as unreadable:
        raise recipe_invalid_refusal(step_id, unreadable) from unreadable
    unread = unread_steps(recipe, request.bind)
    if not settle_only and step_id not in unread:
        _refuse_unavailable_tool(recipe.step(step_id), catalog)
    _refuse_moved_versions(recipe, request, step_id)
    # Before planning, because resolving the identity of a feature reading
    # unpinned tracks against a dataset of mixed schemas already fails -- and
    # failing there is an exception out of the middle of a hash rather than a
    # refusal naming the schemas. Only this step's reading refuses it.
    excluded = set(store.exclusions(request.request_id).entries)
    expansion = request_expansion(
        ds, document, request, quarantined=excluded, catalog=catalog
    )
    refuse_mixed_schemas(
        ds,
        step_id,
        recipe=recipe,
        tracks_run_id=request.tracks_run_id,
        scope=request.scope,
        only=step_id,
        bound=request.stand_ins | unread,
        pinned_variants=expansion.pinned_variants,
        unsettled=expansion.unsettled,
    )

    held = InventoryCache(ds) if inventory is None else inventory
    # A pin is the run its step serves, this step's own included, and it
    # governs over what an attempt's run-log recorded.
    recorded = {**pinned_parents(ds, recipe, request, step_id), **request.pins}

    def planned_now() -> Plan:
        return _plan(
            ds, document, recipe, request, step_id, recorded, excluded, held, catalog
        )

    def left_out(plan: Plan) -> tuple[ExcludedEntry, ...]:
        # A subset records none: the step's own attempt reports what it is without.
        if subset is not None:
            return ()
        return _entries_excluded(plan, step_id, store.exclusions(request.request_id))

    plan = planned_now()
    planned = plan.step(step_id)
    marker: ProbeRecord | None = None
    if subset is not None:
        _refuse_subset(subset, request, plan, planned)
        named = subset.entries if isinstance(subset, NamedSubset) else ()
        marker = _probe_record(request, step_id, subset, sorted(set(named)))

    if step_id in request.bind:
        # After the plan, which refuses at this step a bind the step could not
        # have written: an op step, another storage, or a run that is gone.
        if settle_only and cancel_token is not None:
            cancel_token.raise_if_cancelled()
        return _bound(ds, planned, attempt=attempt, owner=owner)
    if planned.unread:
        # No step that runs reads it, so computing it would spend work that no
        # result uses. Settled in whichever process the attempt runs in.
        if settle_only and cancel_token is not None:
            cancel_token.raise_if_cancelled()
        return _unread(ds, planned, attempt=attempt, owner=owner)
    if planned.emptied:
        # Every entry is left out: there is nothing to compute, under overwrite
        # or refit either.
        if settle_only and cancel_token is not None:
            cancel_token.raise_if_cancelled()
        return _emptied(
            ds,
            planned,
            attempt=attempt,
            owner=owner,
            probe=marker,
            entries_excluded=left_out(plan),
        )
    # A pinned step serves its run and computes nothing, under overwrite or
    # refit too: recomputing it would fit over this request's entries under the
    # pin's name. A feature step with drift work runs, and ``run_feature``
    # recomputes its drifted entries and serves the rest.
    # An entry that fails its feature's own output check keeps a complete step from
    # being answered from the cache, so the attempt renders it again.
    failing: frozenset[Entry] = frozenset()
    if not (overwrite or refit):
        failing = _failing_entries(
            ds, request, planned, excluded, subset, load=not settle_only
        )
    if (
        planned.is_complete
        and not failing
        and (not (overwrite or refit) or step_id in request.pins)
    ):
        if settle_only and cancel_token is not None:
            cancel_token.raise_if_cancelled()
        return _cached(
            ds,
            planned,
            attempt=attempt,
            owner=owner,
            probe=marker,
            entries_excluded=left_out(plan),
        )
    if settle_only:
        raise SettleDeclined(step_id, "would_compute")

    preflight(
        ds,
        plan,
        step_id,
        allow_partial=request.allow_partial,
        parents_failed=parents_failed,
    )
    _refuse_unread_runs(ds, plan, planned)
    lost = parents_dropped_in_scope(ds, plan, step_id, parents_failed)

    def exclude_and_plan(quarantined: frozenset[Entry]) -> Plan:
        # Recorded before re-planning, because an exclusion narrows the scope and
        # a ``scope_dependent`` step's identity *is* its scope: a fit over what is
        # left has to be named for what is left.
        store.exclude(request.request_id, step_id, quarantined, execution_id=attempt)
        excluded.update(quarantined)
        return planned_now()

    narrowed = narrow_by_quarantine(
        store,
        plan,
        step_id,
        allow_partial=request.allow_partial,
        replan=exclude_and_plan,
        failing=failing,
    )
    if narrowed.quarantined:
        if not request.allow_partial:
            raise narrowed.shortfall()
        plan, planned = narrowed.plan, narrowed.planned
        if planned.emptied:
            return _emptied(
                ds,
                planned,
                attempt=attempt,
                owner=owner,
                probe=marker,
                entries_excluded=left_out(plan),
            )
        # The exclusion narrows every step, so it can empty one that this step
        # reads.
        refuse_emptied_parent(plan, planned)
        failing = _failing_entries(
            ds, request, planned, excluded, subset, load=not settle_only
        )
        if planned.is_complete and not failing:
            return _cached(
                ds,
                planned,
                attempt=attempt,
                owner=owner,
                probe=marker,
                entries_excluded=left_out(plan),
            )
    refuse_unresolved_parents(plan, planned)
    asked = asked_with_failing(planned, plan, failing)
    if isinstance(subset, NamedSubset):
        # Every named entry, computed or not: ``run_feature`` serves the computed
        # ones from the cache. One quarantined since the subset was checked has
        # left the target.
        target = step_target(planned, plan)
        asked = tuple(entry for entry in sorted(set(subset.entries)) if entry in target)
    storage, run_id = planned.storage_name, planned.run_id or ""

    # A wait is not a verdict, so it narrows this attempt and decides nothing.
    # An entry that has failed once and is not due yet needs a few more seconds,
    # not a permanent exclusion from a fit.
    waiting = store.waiting_entries(storage, run_id, asked)
    if waiting:
        asked = tuple(entry for entry in asked if entry not in waiting)
        if not asked:
            # Nothing to attempt *yet*, which is not the same as nothing to do:
            # an empty ``asked`` otherwise means "the whole scope", and a step
            # over an empty scope is a legitimate no-op rather than a stall.
            return _stalled(
                ds,
                planned,
                attempt=attempt,
                owner=owner,
                probe=marker,
                entries_excluded=left_out(plan),
            )

    if subset is None:
        return _Ready(
            plan,
            planned,
            asked,
            held,
            parents_dropped=lost,
            entries_excluded=left_out(plan),
            cameras_held=_cameras_held(
                held.get(), planned.artifact, step_target(planned, plan)
            ),
        )
    capable = False
    if isinstance(subset, ProbeSubset):
        # The step's own definition loads here, as it does where the step runs.
        with definition_scope(ds, load=is_definition_slug(planned.spec.feature)):
            feature = build_step_feature(planned.spec)
        capable = process_capable(feature)
        asked = _largest(
            ds,
            planned,
            asked,
            subset.count if capable else min(subset.count, PROBE_THREAD_ENTRIES),
            feature,
        )
    if not asked:
        # An empty ``asked`` runs the whole scope, which a subset never asks for.
        return _stalled(ds, planned, attempt=attempt, owner=owner, probe=marker)
    return _Ready(
        plan,
        planned,
        asked,
        held,
        _probe_record(request, step_id, subset, asked),
        capable,
        lost,
    )


def _unheld_exclusions(
    planned: PlannedStep, exclusions: Exclusions
) -> tuple[Entry, ...]:
    """The entries left out of *planned* whose result the step does not hold.

    A step whose run holds an entry (:attr:`~.plan.PlannedStep.held_exclusions`) has
    lost nothing by the exclusion, unless it is a feature step that excluded the entry
    itself. A feature step computes an entry it holds only when the output fails the
    feature's own check or has drifted. An op is asked for its whole target, so its own
    exclusion can name an entry whose current table it holds. A step with every entry
    left out is planned without a run, so it holds none.

    An entry that another step excluded and whose output here fails the feature's own
    check is not found. Only the built feature can tell, and an attempt that settles a
    ``def:`` step must not import its definition.
    """
    held = set(planned.held_exclusions)
    if planned.kind == "feature":
        held.difference_update(exclusions.by_step.get(planned.step_id, ()))
    return tuple(entry for entry in planned.excluded_entries if entry not in held)


def _entries_excluded(
    plan: Plan, step_id: str, exclusions: Exclusions
) -> tuple[ExcludedEntry, ...]:
    """What the attempt of *step_id* records of the entries it is computed without.

    Each names the first step in plan order that has excluded it.
    """
    excluded_by: dict[Entry, str] = {}
    for step in plan.steps:
        for entry in exclusions.by_step.get(step.step_id, ()):
            _ = excluded_by.setdefault(entry, step.step_id)
    return tuple(
        ExcludedEntry(entry, excluded_by.get(entry, ""))
        for entry in _unheld_exclusions(plan.step(step_id), exclusions)
    )


def _failing_entries(
    ds: Dataset,
    request: Request,
    planned: PlannedStep,
    excluded: Collection[Entry],
    subset: StepSubset | None,
    *,
    load: bool,
) -> frozenset[Entry]:
    """The covered entries of *planned* that fail their feature's own output check.

    The feature of a ``def:`` step is built under its definition's own scope, as
    the run builds it, when *load* is true. Without it no definition is imported,
    so the declared class has no ``check_output`` and the step answers by its
    parquets, as ``step_input_size`` sizes it. A named subset answers for its
    entries alone.
    """
    with definition_scope(ds, load=load and is_definition_slug(planned.spec.feature)):
        failing = step_failing_entries(ds, request, planned, excluded)
    if isinstance(subset, NamedSubset):
        failing &= set(subset.entries)
    return failing


def _refuse_subset(
    subset: StepSubset, request: Request, plan: Plan, planned: PlannedStep
) -> None:
    """Refuse a subset of a step that cannot be run over some of its entries.

    Raises:
        StepRefused: ``subset_refused``, with the ``cause``: ``op_step``,
            ``stand_in`` for a bound or pinned step, ``refit`` for a step the
            request asks to fit again, ``scope_dependent``, or ``outside_target``
            for a named entry the step's target lacks.
    """
    step_id = planned.step_id
    kind = subset.kind
    detail: dict[str, JsonValue] = {}
    cause: SubsetRefusedCause
    if planned.kind == "op":
        cause = "op_step"
        message = f"Step {step_id!r} is an op, which computes its scope whole"
    elif step_id in request.stand_ins:
        cause = "stand_in"
        message = (
            f"Step {step_id!r} serves the run that request {request.request_id!r} "
            f"binds or pins it to, and computes nothing"
        )
    elif planned.unread:
        cause = "unread"
        message = (
            f"Step {step_id!r} is read by no step that runs, because every step "
            f"below it is bound by request {request.request_id!r}, and computes nothing"
        )
    elif id_is_named(request.refit, step_id):
        cause = "refit"
        message = (
            f"Step {step_id!r} is fitted again by request {request.request_id!r}, "
            f"which fits it over its whole attempt. Run the step's own attempt"
        )
    elif planned.scope_dependent:
        cause = "scope_dependent"
        message = (
            f"Step {step_id!r} is named for its whole set of entries, so a run over "
            f"some of them would be another run. Run the step's own attempt"
        )
    else:
        named = subset.entries if isinstance(subset, NamedSubset) else ()
        outside = sorted(set(named) - step_target(planned, plan))
        if not outside:
            return
        cause = "outside_target"
        tokens = [entry_token(group, sequence) for group, sequence in outside]
        message = f"Step {step_id!r} does not cover {', '.join(tokens)}"
        listed: list[JsonValue] = [*tokens]
        detail["entries"] = listed
    raise StepRefused(
        "subset_refused",
        step_id,
        f"{message}, so it runs no {kind} subset.",
        {"cause": cause, **detail},
    )


def _largest(
    ds: Dataset,
    planned: PlannedStep,
    asked: tuple[Entry, ...],
    count: int,
    feature: Feature,
) -> tuple[Entry, ...]:
    """The *count* entries of *asked* with the most input rows, largest first.

    Ordered by :func:`~mosaic.core.pipeline.input_size.by_rows`, the rule the
    step's input-size report and the admission gate order by. An entry whose
    input files cannot be read counts no rows. *feature* is the one the step
    runs.
    """
    measured = step_entry_sizes(ds, planned, asked, feature=feature)
    rows = {
        entry: measured.sizes[entry].rows if entry in measured.sizes else 0
        for entry in asked
    }
    return tuple(by_rows(rows)[:count])


def _probe_record(
    request: Request,
    step_id: str,
    subset: StepSubset,
    entries: Iterable[Entry],
) -> ProbeRecord:
    """The ``probe`` event of a subset attempt over *entries*."""
    return ProbeRecord(
        request_id=request.request_id,
        step=step_id,
        entries=tuple(entry_token(group, sequence) for group, sequence in entries),
        kind=subset.kind,
    )


def _refuse_unavailable_tool(step: Step, catalog: DeclarationCatalog | None) -> None:
    """Refuse a step whose tool this worker lacks, before anything is planned.

    Planning validates the whole recipe, and the step would fail as an invalid
    recipe before its feature ran. Its siblings are planned past it
    (:func:`_plan`).

    Raises:
        ToolUnavailable: The step's feature or op declares a prerequisite that
            this installation does not meet.
    """
    is_feature = isinstance(step, FeatureStepSpec)
    refusal = unavailable_tool(
        "feature" if is_feature else "op",
        step.feature if is_feature else step.kind,
        declaration_catalog() if catalog is None else catalog,
    )
    if refusal is not None:
        raise refusal


def _plan(
    ds: Dataset,
    document: Recipe,
    recipe: Recipe,
    request: Request,
    step_id: str,
    recorded: Mapping[str, str],
    excluded: Iterable[Entry],
    inventory: InventoryCache,
    catalog: DeclarationCatalog | None,
) -> Plan:
    """This step's graph, resolved against what is on disk right now.

    Only a problem at this step refuses it, and a step that needs a tool this
    worker lacks is no problem at another: the step that needs it refuses itself
    first. The dataset can change after the request was submitted, as when an op of
    the graph writes the tracks that a later step reads, and a problem found then
    belongs to the step it names.

    A step that reads the labels of a kind with no variant named, while an entry
    holds two, refuses with ``variant_ambiguous``, also when the second variant
    was written after the submission. A step that reads no labels is not
    refused for it.

    A recipe that no longer validates refuses every step with ``recipe_invalid``.

    A step that would read tracks in a space it does not compute in refuses
    with ``schema_family_mismatch``, the reason a submission gives, also when
    those tracks were written after the submission. So does a step whose
    ``tracks`` reference resolves to a variant of tables of two schema families.

    *document* is the saved recipe, which the plan reads, and *recipe* the steps that
    *request* recorded of it (:func:`~.cameras.request_recipe`).

    Raises:
        StepRefused: The recipe no longer validates (``recipe_invalid``), this
            step reads labels that it cannot choose between
            (``variant_ambiguous``), would read tracks in a space it does not
            compute in, or reads a variant of incompatible schemas
            (``schema_family_mismatch``).
        RecipeRefusedAtStep: The dataset refuses this step otherwise.
    """
    try:
        plan = plan_pipeline(
            ds,
            document,
            request=request,
            recorded=recorded,
            quarantined=excluded,
            inventory=inventory,
            catalog=catalog,
            refuse=False,
            ignore_unavailable=True,
            currency_of=(step_id,),
        )
    except RecipeInvalid as invalid:
        raise recipe_invalid_refusal(step_id, invalid) from invalid
    ambiguous = plan.ambiguous_labels.get(step_id)
    if ambiguous is not None:
        raise labels_variant_refusal(step_id, ambiguous) from ambiguous
    refusal = plan.track_space_refusals.get(step_id)
    if refusal is not None:
        raise StepRefused(
            "schema_family_mismatch", step_id, str(refusal), refusal.detail
        ) from refusal
    refuse_mixed_reads(
        ds,
        recipe,
        {step.step_id: step for step in plan.steps},
        targets={step_id: step_target(plan.step(step_id), plan)},
        exempt=request.stand_ins,
    )
    own = tuple(problem for problem in plan.problems if problem.step == step_id)
    if own:
        raise RecipeRefusedAtStep(step_id, replace(plan, problems=own))
    return plan


def _cameras_held(
    inv: DatasetInventory, ref: ArtifactRef | None, target: frozenset[Entry]
) -> int:
    """Count the cameras of *target* that a media variant has written.

    A variant covers an entry once every camera of it is written, so its progress is
    counted in cameras. 0 for an artifact of any other kind.
    """
    if not isinstance(ref, MediaVariantRef):
        return 0
    return sum(
        (group, sequence) in target for group, sequence, _ in inv.coverage(ref).present
    )


def _measured(
    ds: Dataset, ready: _Ready, outcome: StepOutcome, rowless: AbstractSet[Entry]
) -> StepOutcome:
    """The outcome with what the attempt actually achieved measured onto it.

    Measured off the artifact rather than by re-planning the graph, because the
    question is about one step and re-resolving every identity to answer it would
    cost more than the step that just ran.

    **A stall is reported, never raised here.** The queued path exits cleanly and
    lets the consumer refuse at its own preflight, which is where a shortfall
    belongs; the sequential runner reads this state and stops. Raising in both
    would put the refusal in two places with two different messages.

    A media variant's attempt that wrote a camera made progress, though the entry
    stays short of another one, so it is compared by cameras (:func:`_cameras_held`).

    An attempt has not stalled when every entry still missing is one of *rowless*,
    the entries it reports to have no rows to compute, as after a frame window or
    a pair filter removed them all. The step stays partial, and the next attempt
    tries them again.
    """
    plan, planned, inventory = ready.plan, ready.planned, ready.held
    _ = inventory.revalidate()
    target = step_target(planned, plan)
    converts = planned.spec.op_kind == ConvertTracksOp.kind
    # A conversion writes entries that the plan's scope did not hold, so its
    # variant is read whole and its target grows by what the variant now holds.
    inv = inventory.get(
        scope=Scope(entries=sorted(target)) if target and not converts else None
    )
    produced = _produced_ref(planned, outcome.run_id)
    view = coverage_against(inv, produced, target)
    if converts:
        target = target | view.coverage.present
        view = coverage_against(inv, produced, target)
        view, _ = conversion_view(ds, planned.spec.params, planned, inv, view)
        target = view.coverage.target
    measured = replace(outcome, covered=view.held, target=len(target))
    if outcome.subset:
        # A subset leaves the rest of the target to the step's own attempt, and
        # one whose entries were already computed has not stalled.
        return measured
    # An artifact that reads complete after the attempt did not stall, whatever
    # the count.
    before, after = len(planned.coverage.covered), view.held
    if isinstance(produced, MediaVariantRef):
        before, after = ready.cameras_held, _cameras_held(inv, produced, target)
    missing = view.coverage.missing
    only_rowless = bool(missing) and missing <= rowless
    if (
        view.status not in COMPLETE_STATUSES
        and not only_rowless
        and is_stalled(
            exited_clean=True, terminal=True, covered_before=before, covered_after=after
        )
    ):
        return replace(measured, state="stalled")
    return measured


def _produced_ref(planned: PlannedStep, run_id: str) -> ArtifactRef | None:
    """What to look up what this attempt produced by.

    A feature's identifier can legitimately move between the plan and the run --
    that is what a ``scope_dependent`` step does whenever fewer entries complete
    than were intended -- so its reference is rebuilt from what was recorded. An
    op's cannot move, its identity being a function of the params the plan handed
    execution, so its planned reference still answers.
    """
    if planned.kind == "feature" and run_id:
        return FeatureRunRef(name=planned.storage_name, run_id=run_id)
    return planned.artifact


def _refuse_moved_versions(recipe: Recipe, request: Request, step_id: str) -> None:
    """Refuse when a producer's version has moved underneath an open request.

    A request completes against the versions it started with, and every request
    records which those were. Otherwise an upgrade partway through resolves the
    early steps under the old versions and the later ones under the new, so one
    submission silently spans two identity regimes and its later steps read as
    absent with no fault anywhere to point at.

    Reported rather than silently re-planned: a resubmit re-resolves every
    version and is the cheap way forward, because everything already on disk
    under the old identifiers stays a cache hit for whatever still names them.

    A ``def:`` step's version is the ``version`` of the sidecar of the version
    the request pins (:func:`~.resolve.declared_version`).
    """
    for step in recipe.steps:
        pinned = request.step_versions.get(step.id)
        if not pinned:
            # A request that pinned nothing for this step, or a producer that
            # declares no version, has nothing to compare. Silence here is the
            # honest answer; the alternative would refuse every request written
            # before versions were pinned.
            continue
        is_feature = isinstance(step, FeatureStepSpec)
        name = step.feature if is_feature else step.kind
        installed = declared_version("feature" if is_feature else "op", name)
        if installed and installed != pinned:
            raise StepRefused(
                "version_moved",
                step_id,
                f"{name!r} is version {installed!r} here, but request "
                f"{request.request_id!r} was resolved against {pinned!r}. "
                f"Running now would put this request's steps under two identity "
                f"schemes; submit it again to resolve every version afresh.",
                {
                    "moved_step": step.id,
                    "runs": name,
                    "pinned": pinned,
                    "installed": installed,
                },
            )


def asks_every_entry(planned: PlannedStep, plan: Plan) -> bool:
    """Whether *planned* is asked for every entry of the dataset.

    True when neither the request nor a step scope narrows the step, and the step
    has no entries of its own (:func:`~.plan.in_expansion`). A step that expands per
    camera has, one per id, and so have a step that reads several cameras and the
    steps that read it. The entry tuple a step runs over can be the remainder of a
    resumed run or the entries left after a quarantine, and it does not answer this.
    """
    return (
        plan.covers_dataset
        and plan.step_scope(planned.step_id) is None
        and not in_expansion(plan, planned.step_id)
    )


def _run(
    ds: Dataset,
    planned: PlannedStep,
    asked: tuple[Entry, ...],
    *,
    asks_every_entry: bool,
    tag_revision: LabelRevisionRef | None,
    scoring_revisions: Mapping[str, int],
    attempt: str,
    overwrite: bool,
    refit: bool,
    store: FailureStore,
    owner: str,
    cancel_token: CancelToken | None,
    parallel: ParallelSettings | None,
    measure_worker_base: bool = False,
    probe: ProbeRecord | None = None,
    process_pair: bool = False,
    parents_dropped: Sequence[DroppedEntry] = (),
    entries_excluded: Sequence[ExcludedEntry] = (),
    refuse_kept_over: int | None = None,
    rowless: set[Entry],
) -> StepOutcome:
    """Do the work, and record what it lost.

    With *process_pair*, *asked* is five entries largest first, and the last two run
    as a pair of worker processes after the first three, as a second phase of the
    one attempt (:data:`_PROBE_PROCESS_PARALLEL`). Each phase's settings pass
    through :func:`~..parallelism.effective_parallel`, and a phase left with one
    worker runs its entries one at a time in threads. The worker-base measure is
    left to the process workers there, which measure themselves, and kept where the
    process phase has no worker processes.

    A feature step's entry that finds no rows and holds an earlier result raises
    :class:`~.step_preflight.EarlierResultKept` when *refuse_kept_over* gives the
    size of the step's target, and is returned in the outcome otherwise.

    A step whose identity the plan could not resolve is run anyway: the deferral
    blocks the *preview*, and by the time the step starts the artifact its
    identity covers is on disk and it names itself.
    """
    # An op runs under the selector the plan gave it, rather than the entry tuple
    # *asked* enumerates from it. The planner resolved this same selector for
    # plan_identity, and a step cannot cover more than the identifier it was
    # minted for.
    scope = (
        planned.spec.entries
        if planned.kind == "op"
        else Scope(entries=sorted(asked))
        if asked
        else Scope()
    )
    if planned.has_intended_entries and scope.is_unset:
        raise ScopeRefused(
            f"step {planned.step_id!r}: the scope selects no entry, and a run "
            f"without one would cover every entry"
        )
    if planned.kind == "op":
        with (
            parents_dropped_for_job(parents_dropped),
            entries_excluded_for_job(entries_excluded),
        ):
            run_id = run_op(
                ds,
                planned.spec.op_kind,
                build_step_op_params(planned.spec),
                scope=scope,
                overwrite=overwrite,
                execution_id=attempt,
                owner=owner,
                cancel_token=cancel_token,
                step_id=planned.step_id,
                parallel=parallel,
            )
        return StepOutcome(
            step_id=planned.step_id,
            kind="op",
            run_id=run_id,
            state="ran",
            planned_run_id=planned.run_id,
            execution_id=attempt,
            failed_entries=_entries_the_attempt_lost(ds, attempt),
        )

    spec = planned.spec
    kept_entries: list[Entry] = []

    def keep(
        run_id: str,
        empty: tuple[Entry, ...],
        failed: tuple[str, ...],
        nothing_computed: bool,
    ) -> bool:
        # Such an entry wrote nothing, so an output that an earlier run of this id
        # wrote for it is still in place, here or behind a link.
        roots = feature_run_roots(ds, planned.storage_name, run_id)
        rowless.update(entry for entry in empty if make_entry_key(*entry) not in failed)
        kept = tuple(entry for entry in empty if _holds_rows(entry, roots))
        kept_entries.extend(kept)
        all_kept = set(failed) <= {make_entry_key(*entry) for entry in kept}
        # A run that computed nothing and lost another entry fails for that.
        other_failure = nothing_computed and not all_kept
        if not kept or refuse_kept_over is None or other_failure:
            return all_kept
        _record_entry_outcomes(
            store, planned, run_id, asked, failed, kept=kept, execution_id=attempt
        )
        raise EarlierResultKept(planned.step_id, kept, refuse_kept_over)

    try:
        # The step's own definition loads here, and no other.
        with definition_scope(ds, load=is_definition_slug(spec.feature)):
            feature = build_step_feature(spec)
        # Resolved from the built feature: a recipe does not say whether a feature
        # is parallelizable, and a feature that defines ``set_scope`` cannot run in
        # process workers.
        chosen = effective_parallel(
            parallel,
            parallelizable=feature.parallelizable,
            process_capable=process_capable(feature),
        )
        several = chosen.workers > 1
        phases = (
            _probe_phases(feature, asked, measure_worker_base=measure_worker_base)
            if process_pair
            else None
        )
        with (
            parents_dropped_for_job(parents_dropped),
            entries_excluded_for_job(entries_excluded),
            empty_loads_for_job(keep),
        ):
            result = run_feature(
                ds,
                feature,
                parallel_workers=chosen.workers if several else None,
                parallel_mode=chosen.mode,
                min_free_memory_fraction=(
                    chosen.min_free_memory_fraction if several else 0.0
                ),
                admission_margin=chosen.admission_margin if several else 0.0,
                measure_worker_base=measure_worker_base,
                probe=probe,
                phases=phases,
                scope=None if scope.is_unset else scope,
                asks_every_entry=asks_every_entry,
                overwrite=overwrite,
                refit=refit,
                tracks_run_id=spec.tracks_run_id,
                tag_revision=tag_revision,
                scoring_revisions=scoring_revisions,
                labels_run_id=spec.labels_run_id,
                overlap_frames=spec.overlap_frames,
                join=spec.join,
                filter_start_frame=spec.filter_start_frame,
                filter_end_frame=spec.filter_end_frame,
                filter_start_time=spec.filter_start_time,
                filter_end_time=spec.filter_end_time,
                execution_id=attempt,
                owner=owner,
                cancel_token=cancel_token,
            )
    except Cancelled:
        # A cancel is not counted as a failure, because backoff and quarantine
        # read the failure count.
        raise
    except EarlierResultKept:
        # Not a failure of the step, so backoff and quarantine do not count it.
        raise
    except RunRootHeld:
        # Another execution is fitting this run. Contention is not a failure of
        # the step, so backoff and quarantine do not count it either.
        raise
    except Exception as exc:
        if isinstance(exc, Refusal) and exc.reason == "execution_running":
            # Another process runs this attempt's execution id. That is
            # contention, not a failure of the step, so backoff and quarantine
            # do not count it.
            raise
        store.note_step_failure(
            (planned.storage_name, planned.run_id or ""),
            error=f"{type(exc).__name__}: {exc}",
            execution_id=attempt,
        )
        raise
    if result.run_id is None:
        # ``Result.run_id`` is optional because a *reference* may name the latest
        # run rather than one identifier; a Result a run just produced always
        # carries the name it produced it under. Refused rather than coerced,
        # because an outcome recording an empty identifier is a lie about what is
        # on disk, and every step below reads it.
        raise RuntimeError(
            f"step {planned.step_id!r} ran but recorded no run_id, so nothing "
            f"below it can name what it produced"
        )
    _record_entry_outcomes(
        store,
        planned,
        result.run_id,
        asked,
        result.failed_entries,
        kept=kept_entries,
        execution_id=attempt,
    )
    store.clear_step((planned.storage_name, result.run_id))
    return StepOutcome(
        step_id=planned.step_id,
        kind="feature",
        run_id=result.run_id,
        state="stalled" if kept_entries else "ran",
        stale_entries=tuple(kept_entries),
        planned_run_id=planned.run_id,
        execution_id=attempt,
        failed_entries=result.failed_entries,
    )


def _entries_the_attempt_lost(ds: Dataset, attempt: str) -> tuple[str, ...]:
    """The entries that the run-log of *attempt* records as lost, each once.

    An op reports its losses through its run-log alone: ``run_op`` returns a bare
    run id. The log holds what the op failed and what a shared-mode attempt left to
    a holder that wrote no row. A step that lost either reads ``partial``.
    """
    keys = read_entry_error_keys(run_log_dir(ds.base_dir), attempt)
    return tuple(dict.fromkeys(keys))


def _probe_phases(
    feature: Feature, asked: tuple[Entry, ...], *, measure_worker_base: bool
) -> tuple[ApplyPhase, ApplyPhase]:
    """The two phases of a probe of five entries: threads, then a process pair.

    Args:
        feature: The feature the step runs.
        asked: The five entries, largest first.
        measure_worker_base: Whether the probe measures a process worker's base,
            which the process pair does itself where it runs in processes.
    """
    thread, process = (
        effective_parallel(
            settings,
            parallelizable=feature.parallelizable,
            process_capable=process_capable(feature),
        )
        for settings in (_PROBE_PARALLEL, _PROBE_PROCESS_PARALLEL)
    )
    in_processes = process.workers > 1 and process.mode == "process"
    measure = measure_worker_base and not in_processes
    return (
        ApplyPhase(
            entries=asked[:PROBE_THREAD_ENTRIES],
            workers=thread.workers,
            mode=thread.mode,
            admission_margin=thread.admission_margin if thread.workers > 1 else 0.0,
            measure_worker_base=measure,
        ),
        ApplyPhase(
            entries=asked[PROBE_THREAD_ENTRIES:],
            workers=process.workers,
            mode=process.mode,
            admission_margin=process.admission_margin if process.workers > 1 else 0.0,
            measure_worker_base=measure,
        ),
    )


def _holds_rows(entry: Entry, roots: Sequence[Path]) -> bool:
    """Whether the output that is read for *entry* holds rows.

    The output of the first of *roots* that has one is read. One of no rows, such
    as a filter's, holds no result that could be taken for a current one.
    """
    for root in roots:
        path = build_output_path(*entry, root)
        if path.exists():
            return output_n_rows(path) > 0
    return False


def _record_entry_outcomes(
    store: FailureStore,
    planned: PlannedStep,
    run_id: str,
    asked: tuple[Entry, ...],
    failed_keys: tuple[str, ...],
    *,
    kept: Sequence[Entry],
    execution_id: str,
) -> None:
    """Count what attempt *execution_id* lost, and forget what it recovered.

    An entry of *kept* holds an earlier result and no rows to compute another from.
    It is neither counted nor cleared, so that it is computed as soon as its rows are
    back.

    Keyed by entry rather than by step, because a deterministically bad sequence
    would otherwise quarantine a whole branch: one corrupt video is a reason to
    stop retrying that video, not to stop the pipeline.
    """
    by_key = {
        make_entry_key(group, sequence): (group, sequence) for group, sequence in asked
    }
    failed: set[Entry] = set()
    kept_keys = {make_entry_key(*entry) for entry in kept}
    for key in failed_keys:
        if key in kept_keys:
            continue
        entry = by_key.get(key)
        if entry is None:
            # An entry key nothing asked for: the run widened its own scope, or
            # the key spells something this map cannot reverse. Recorded against
            # the step rather than dropped, since losing the count would be
            # losing the bound on retrying it.
            store.note_step_failure(
                (planned.storage_name, run_id),
                error=f"entity {key} failed",
                execution_id=execution_id,
            )
            continue
        failed.add(entry)
        store.note_entry_failure(
            (planned.storage_name, run_id, entry[0], entry[1]),
            error=f"entity {key} failed",
            execution_id=execution_id,
        )
    for entry in asked:
        if entry not in failed and entry not in kept:
            store.clear_entry((planned.storage_name, run_id, entry[0], entry[1]))


def _cached(
    ds: Dataset,
    planned: PlannedStep,
    *,
    attempt: str,
    owner: str,
    probe: ProbeRecord | None = None,
    entries_excluded: Sequence[ExcludedEntry] = (),
) -> StepOutcome:
    """The record for a step whose artifact already answered for its whole scope.

    It still writes a run-log. A queue releases a child on its parent's terminal
    record and a child pins its parent's identity from the same file, so a step
    that legitimately did nothing must be as legible as one that did everything.

    ``entries_written`` is the artifact's coverage -- the same number the outcome
    reports as ``covered``, by the same rule -- so the log and the outcome cannot
    disagree about one step. Deliberately not zero: the field counts what the scope
    holds at the end of the attempt, cache hits included, and a cached step holds
    all of it. Zero would read as a step that lost everything.

    The log also records that count as its progress, ``covered`` of ``covered``,
    so a status reads the step as complete and not as 0 of 0.

    A subset attempt answered from the cache records its *probe* event too.
    """
    covered = len(planned.coverage.target)
    _record_terminal(
        ds,
        attempt,
        kind=planned.kind,
        target=planned.storage_name or planned.runs,
        owner=owner,
        run_id=planned.run_id or "",
        cache_hit=True,
        entries_written=covered,
        progress_total=covered,
        gpu_card=leased_card(),
        probe=probe,
        entries_excluded=entries_excluded,
    )
    return StepOutcome(
        step_id=planned.step_id,
        kind=planned.kind,
        run_id=planned.run_id or "",
        state="cached",
        planned_run_id=planned.run_id,
        execution_id=attempt,
        covered=covered,
        target=covered,
        subset="" if probe is None else probe.kind,
    )


def _bound(
    ds: Dataset, planned: PlannedStep, *, attempt: str, owner: str
) -> StepOutcome:
    """The record of a step that the request binds to a run.

    Nothing is computed: the step is the pinned run. It is recorded as a full
    cache hit of that run, which a cleanup does not count as written, so a queue
    releases the steps below it and they pin the run from this record.
    """
    run_id = planned.run_id or ""
    _record_terminal(
        ds,
        attempt,
        kind="feature",
        target=planned.storage_name,
        owner=owner,
        run_id=run_id,
        cache_hit=True,
        gpu_card=leased_card(),
    )
    return StepOutcome(
        step_id=planned.step_id,
        kind="feature",
        run_id=run_id,
        state="bound",
        planned_run_id=planned.run_id,
        execution_id=attempt,
    )


def _unread(
    ds: Dataset, planned: PlannedStep, *, attempt: str, owner: str
) -> StepOutcome:
    """The record of a step that no step which runs reads.

    Nothing is computed and no run is named: the step is recorded as a cache hit
    with no run id, which releases whatever waits on it. The steps below it are
    bound and read none of it.
    """
    return _settled_without_a_run(
        ds, planned, state="unread", attempt=attempt, owner=owner
    )


def _emptied(
    ds: Dataset,
    planned: PlannedStep,
    *,
    attempt: str,
    owner: str,
    probe: ProbeRecord | None = None,
    entries_excluded: Sequence[ExcludedEntry] = (),
) -> StepOutcome:
    """The record of a step whose every entry is left out.

    It reads as cached over no entry: nothing is computed and no run is named.
    """
    return _settled_without_a_run(
        ds,
        planned,
        state="cached",
        attempt=attempt,
        owner=owner,
        probe=probe,
        entries_excluded=entries_excluded,
    )


def _settled_without_a_run(
    ds: Dataset,
    planned: PlannedStep,
    *,
    state: Literal["cached", "unread"],
    attempt: str,
    owner: str,
    probe: ProbeRecord | None = None,
    entries_excluded: Sequence[ExcludedEntry] = (),
) -> StepOutcome:
    """Record a finished cache hit with no run id, which releases what waits on it."""
    _record_terminal(
        ds,
        attempt,
        kind=planned.kind,
        target=planned.storage_name or planned.runs,
        owner=owner,
        cache_hit=True,
        gpu_card=leased_card(),
        probe=probe,
        entries_excluded=entries_excluded,
    )
    return StepOutcome(
        step_id=planned.step_id,
        kind=planned.kind,
        run_id="",
        state=state,
        execution_id=attempt,
        subset="" if probe is None else probe.kind,
    )


def _stalled(
    ds: Dataset,
    planned: PlannedStep,
    *,
    attempt: str,
    owner: str,
    probe: ProbeRecord | None = None,
    entries_excluded: Sequence[ExcludedEntry] = (),
) -> StepOutcome:
    """The record for a step with nothing left it is allowed to attempt.

    Distinct from a failure on purpose. A step whose remaining entries are all
    held back has not gone wrong -- somebody decided to proceed without them --
    and reporting it as an error would invite a retry that cannot succeed.

    ``entries_written`` is what the scope already holds, matching the ``covered``
    on the outcome below. A stall is not a cache hit: the work was not found done,
    it was found unattemptable.
    """
    _record_terminal(
        ds,
        attempt,
        kind=planned.kind,
        target=planned.storage_name or planned.runs,
        owner=owner,
        run_id=planned.run_id or "",
        entries_written=len(planned.coverage.covered),
        gpu_card=leased_card(),
        probe=probe,
        entries_excluded=entries_excluded,
    )
    return StepOutcome(
        step_id=planned.step_id,
        kind=planned.kind,
        run_id=planned.run_id or "",
        state="stalled",
        planned_run_id=planned.run_id,
        execution_id=attempt,
        covered=len(planned.coverage.covered),
        target=len(planned.coverage.target),
        subset="" if probe is None else probe.kind,
    )


def _record_terminal(
    ds: Dataset,
    execution_id: str,
    *,
    kind: str,
    target: str,
    owner: str,
    run_id: str = "",
    error_json: str = "",
    cache_hit: bool = False,
    entries_written: int = 0,
    progress_total: int = 0,
    cancelled: bool = False,
    gpu_card: str = "",
    probe: ProbeRecord | None = None,
    entries_excluded: Sequence[ExcludedEntry] = (),
) -> None:
    """Write a whole attempt record for a step that runs nothing itself.

    The cases are a refusal, a cache hit, a stall and a step cancelled before it
    started (:func:`record_step_ended`). Each needs a
    run-log for the same reason: it is the release signal and the identity a child
    pins. Written directly rather than through ``job_context`` because that context
    brackets an attempt that *does* work, and a second writer on one file is what
    the run-log format rules out.

    *probe* marks a subset attempt, and is written right after ``started``, as are
    *entries_excluded*, the entries that the step goes on without.

    *progress_total* is the count of a step that found all its work done: the
    record declares it as the total and reports all of it complete. Zero writes
    no progress.

    *gpu_card* is the card of the process that makes the record
    (:func:`~mosaic.core.pipeline.gpu_lease.leased_card`). A driver recording a step
    it did not run names none.

    Every fact is written *before* the terminal event. A queue projects an attempt
    the moment it sees one, so anything appended after it is a fact that exists on
    disk and never reaches the ledger.
    """
    log = JsonlRunLog(run_log_path(ds.base_dir, execution_id), execution_id)
    try:
        log.started(
            kind=kind,
            target=target,
            owner=owner,
            host=socket.gethostname(),
            gpu_card=gpu_card,
        )
        if probe is not None:
            probe.write(log)
        if entries_excluded:
            log.entries_excluded(entries_excluded)
        if run_id:
            log.set_run_id(run_id)
        if cache_hit:
            log.cache_hit()
        if progress_total:
            log.set_total(progress_total)
            log.heartbeat(progress_total, progress_total)
        log.entries_written(entries_written)
        if cancelled:
            log.cancelled()
        elif error_json:
            log.failed(error_json)
        else:
            log.finished()
    finally:
        log.close()


def record_step_ended(
    ds: Dataset,
    execution_id: str,
    *,
    step_id: str,
    owner: str,
    status: Literal["failed", "cancelled"],
    error_json: str = "",
) -> None:
    """Record the terminal event of a step attempt whose process wrote none.

    A driver calls it for a step that it cancels before the step starts, and for
    a step whose process exited without a terminal event. A cancel of a request
    without a running driver calls it for each step that has not started. An
    attempt without a run-log is recorded whole, under :data:`STEP_RUN_KIND`. An
    attempt with one has its terminal event appended
    (:func:`~mosaic.runlog.record_exited_attempt`).

    Args:
        ds: The dataset holding the run-logs.
        execution_id: The attempt.
        step_id: Its step, recorded as the target of a whole record.
        owner: Recorded on a whole record.
        status: The terminal status to record.
        error_json: The failure to record with ``failed``, which requires one.

    Raises:
        ValueError: *status* is ``failed`` and *error_json* is empty.
    """
    if status == "failed" and not error_json:
        raise ValueError("a failed step is recorded with the error that ended it")
    logs = run_log_dir(ds.base_dir)
    if read_run(logs, execution_id) is not None:
        record_exited_attempt(logs, execution_id, status, error_json)
        return
    _record_terminal(
        ds,
        execution_id,
        kind=STEP_RUN_KIND,
        target=step_id,
        owner=owner,
        error_json=error_json,
        cancelled=status == "cancelled",
    )

"""The rows, memory and time that the steps of a plan are expected to cost.

:func:`plan_estimates` answers for each step that still computes something. The
rows come from the footers of its input files, the times and the measured
memory from the last run of the step (:mod:`~.last_run`), and a calculated memory
figure from the ``memory_need`` hook of the step's feature. It reads a finished
plan, writes nothing and takes no lock. An input that is missing or broken gives
a reason and no error.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

from mosaic.byte_sizes import format_size
from mosaic.core.filter_bounds import TimeWindow
from mosaic.run_cost import RunCost

from .._views import feature_references, views_of
from ..definitions.loader import definition_ref_of
from ..definitions.scope import definition_scope
from ..fit_scope import (
    FitStateUnreadable,
    fit_references,
    read_fit_scope,
)
from ..index import feature_run_roots, fit_state_root, resolve_artifact_file
from ..input_size import EntryFooters, footer_files, read_entry_footers
from ..loading import stacks_inputs
from ..memory_limit import MEMORY_SHARE, exceeds_memory_share, usable_memory_bytes
from ..memory_need import (
    EntryTable,
    MemoryNeed,
    NeedsMemory,
    StepInput,
    UnknownMemoryNeed,
)
from ..params_facts import params_identity_digest
from ..parquet_reader import ParquetFooterMemo, memoized_footers
from ..resolve import resolve_references
from .input_size import ManifestMemo, StepEntryFiles, step_entry_files
from .last_run import LastRun, LastRuns, NoLastRun, RowsRead, RunSearch
from .plan import asked_of
from .resolve import build_step_feature
from .step_preflight import emptied_parent_message, emptied_parents
from .wire import LastRunWire, Problem, StepEstimateWire

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset
    from mosaic.core.entry import Entry
    from mosaic.runlog import MachineFacts

    from ..parquet_reader import FooterColumn
    from ..types import Feature
    from .plan import Plan, PlannedStep

__all__ = [
    "FILE_LIMIT",
    "OTHER_SETTINGS",
    "PlanEstimates",
    "machine_text",
    "plan_estimates",
]

FILE_LIMIT: Final = 2000
"""The input files that one call reads the footers of."""

OTHER_SETTINGS: Final = "the last run had other settings"
"""The part of a ``runtime_reason`` that says the last run's params are known to differ."""


@dataclass(frozen=True, slots=True)
class PlanEstimates:
    """What :func:`plan_estimates` found.

    Attributes:
        steps: The estimate of each asked step that computes something, by id.
        cautions: What the estimates warn of, beyond the cautions of the plan.
    """

    steps: Mapping[str, StepEstimateWire]
    cautions: tuple[Problem, ...]


@dataclass(frozen=True, slots=True)
class _Estimable:
    """A step that is looked at: its feature and what its last run is found with."""

    feature: Feature
    search: RunSearch


@dataclass(frozen=True, slots=True)
class _Rows:
    """The input rows of a step, or why they are unknown.

    Attributes:
        rows: The rows summed over the entries, ``None`` when unknown.
        reason: Why the rows are unknown, ``""`` when they are not.
        found: The files of each entry, ``None`` when they could not be listed.
        footers: What the footers of each entry say, for the entries read.
    """

    rows: int | None
    reason: str
    found: StepEntryFiles | None = None
    footers: Mapping[Entry, EntryFooters] | None = None


@dataclass(frozen=True, slots=True)
class _Fit:
    """Whether a run of a step would fit.

    Attributes:
        due: Whether the run fits.
        unreadable: Why the run's fit record cannot be read, ``""`` when it can.
            The run refuses such a record, so ``due`` is then ``False``.
    """

    due: bool
    unreadable: str = ""


def plan_estimates(
    ds: Dataset, plan: Plan, steps: Collection[str] | None = None
) -> PlanEstimates:
    """Estimate the rows, memory and time of the steps of *plan*.

    A step that is complete, bound, pinned, unread or emptied computes nothing
    and has no estimate. A step that the plan reads as complete has none also
    when a step above it will change its input, although a run may then fit it
    again. The input files and the run-logs are read within limits
    that are spent in plan order, so the estimate of a step does not depend on
    which steps are asked for.

    Args:
        ds: The dataset, which may be opened read-only.
        plan: The plan of a recipe over *ds*.
        steps: The ids of the steps to estimate, or ``None`` for every step.

    Returns:
        The estimates, in plan order, and a caution for each step whose
        calculated memory figure is above the share of the free memory that
        its run accepts.

    Raises:
        KeyError: An id of *steps* names no step of *plan*.
    """
    order = [planned.step_id for planned in plan.steps]
    if steps is None:
        wanted = frozenset(order)
    else:
        wanted = frozenset(plan.step(step_id).step_id for step_id in steps)
    end = max((order.index(step_id) + 1 for step_id in wanted), default=0)
    looked_at = [planned for planned in plan.steps[:end] if _computes(planned, plan)]
    estimates: dict[str, StepEstimateWire] = {}
    needs: dict[str, MemoryNeed] = {}
    with (
        definition_scope(ds, load=False),
        memoized_footers(ParquetFooterMemo()),
    ):
        found: dict[str, _Estimable | str] = {
            planned.step_id: _estimable(planned, plan) for planned in looked_at
        }
        last_runs = LastRuns(
            ds,
            {
                step_id: step.search
                for step_id, step in found.items()
                if isinstance(step, _Estimable)
            },
        )
        counted: set[Path] = set()
        manifests = ManifestMemo(ds)
        for planned in looked_at:
            step = found[planned.step_id]
            asked = planned.step_id in wanted
            if isinstance(step, str):
                if asked:
                    estimates[planned.step_id] = _nothing(step)
                continue
            waiting = _work_above(planned, plan)
            digest, unresolved = (
                _params_digest(ds, planned, plan, step.feature, waiting=bool(waiting))
                if asked
                else (None, "")
            )
            if waiting or unresolved:
                inputs = _Rows(None, waiting or unresolved)
            else:
                inputs = _input_rows(
                    ds,
                    planned,
                    plan,
                    step.feature,
                    counted,
                    manifests,
                    opened=asked,
                )
            if asked:
                fit = _due_fit(ds, planned)
                if waiting or unresolved:
                    need = UnknownMemoryNeed(waiting or unresolved)
                else:
                    need = _memory_need(ds, planned, step.feature, inputs, fit)
                if isinstance(need, MemoryNeed):
                    needs[planned.step_id] = need
                # Without a digest the step's params are not known, so nothing
                # is known of how the last run's differ.
                estimates[planned.step_id] = _estimate(
                    inputs,
                    last_runs.find(planned.step_id, digest),
                    fit,
                    need,
                    compared=digest is not None,
                )
    return PlanEstimates(steps=estimates, cautions=_memory_cautions(needs))


def _computes(planned: PlannedStep, plan: Plan) -> bool:
    """Whether the step still computes something."""
    return not (
        planned.is_complete
        or planned.step_id in plan.bound
        or planned.step_id in plan.pinned
        or planned.unread
        or planned.emptied
    )


def _estimable(planned: PlannedStep, plan: Plan) -> _Estimable | str:
    """What the step is estimated from, or why it has no figure at all."""
    if planned.kind == "op":
        return "it is an op, which has no estimate"
    for problem in plan.problems:
        if problem.step == planned.step_id:
            # The problem is in the plan's problems, and can be long.
            return "the plan refuses this step, and its problems say why"
    try:
        feature = build_step_feature(planned.spec)
    except Exception as exc:
        return _failure("its feature cannot be built", exc)
    # A run over its whole scope is recorded as a fit is, whether it learns or not.
    definition = definition_ref_of(type(feature))
    spec = planned.spec
    search = RunSearch(
        storage=planned.storage_name,
        version=feature.version,
        fits=planned.fits or planned.scope_dependent,
        definition=None if definition is None else definition.digest,
        rows_read=RowsRead(
            frame_range=(spec.filter_start_frame, spec.filter_end_frame),
            time_range=TimeWindow(spec.filter_start_time, spec.filter_end_time),
            overlap_frames=spec.overlap_frames,
            join=spec.join,
        ),
    )
    return _Estimable(feature, search)


def _work_above(planned: PlannedStep, plan: Plan) -> str:
    """Why the step waits for a step above it, ``""`` when it does not.

    The walk goes up the data parents and stops at a step that is bound, pinned,
    unread or emptied, which holds what it will hold.
    """
    pending = list(planned.data_parents)
    seen: set[str] = set()
    while pending:
        step_id = pending.pop(0)
        if step_id in seen:
            continue
        seen.add(step_id)
        parent = plan.step(step_id)
        if (
            step_id in plan.bound
            or step_id in plan.pinned
            or parent.unread
            or parent.emptied
        ):
            continue
        if not parent.is_complete:
            return f"it reads step {step_id!r}, which still has work to do"
        pending.extend(parent.data_parents)
    return ""


def _params_digest(
    ds: Dataset,
    planned: PlannedStep,
    plan: Plan,
    feature: Feature,
    *,
    waiting: bool,
) -> tuple[str | None, str]:
    """The digest of the params a run of the step would record, and any failure.

    The references of *feature* are pinned in place. While the step waits, a
    step above may have no run yet. A params reference that names no run then
    stands for one that is still to be written, so no earlier run has the same
    params, whatever run its storage holds now.
    """
    unwritten = (
        waiting
        and any(plan.step(parent).run_id is None for parent in planned.data_parents)
        and any(
            not where.startswith("inputs[")
            and reference.feature
            and reference.run_id is None
            for where, reference in feature_references(feature)
        )
    )
    try:
        _ = resolve_references(
            ds, feature, unchecked_models=type(feature.params).model_fields
        )
    except Exception as exc:
        return None, _failure("its inputs cannot be resolved", exc)
    if unwritten:
        return None, ""
    return params_identity_digest(feature.params), ""


def _input_rows(
    ds: Dataset,
    planned: PlannedStep,
    plan: Plan,
    feature: Feature,
    counted: set[Path],
    manifests: ManifestMemo,
    *,
    opened: bool,
) -> _Rows:
    """The input rows of the entries the step would compute.

    The files of the step that no earlier step has are added to *counted*. A step
    that would take *counted* past :data:`FILE_LIMIT` adds none.

    Args:
        ds: The dataset.
        planned: The step.
        plan: Its plan.
        feature: The step's feature.
        counted: The files of the steps before this one.
        manifests: The manifests of the call, shared by steps that read the
            same files.
        opened: Whether the footers are read. A step that is not asked for has
            its files counted and no more.
    """
    emptied = emptied_parents(plan, planned)
    if emptied:
        return _Rows(None, emptied_parent_message(planned.step_id, emptied[0]))
    try:
        found = step_entry_files(
            ds,
            planned,
            asked_of(planned, plan),
            feature=feature,
            manifests=manifests,
        )
    except Exception as exc:
        return _Rows(None, _failure("its input files cannot be listed", exc))
    # A missing table leaves its entry out, so it is named before what is left.
    if found.missing:
        return _Rows(None, f"{found.missing[0]} is missing")
    if found.reason:
        return _Rows(None, found.reason)
    files = footer_files(found.entries.values())
    if len(counted | files) > FILE_LIMIT:
        reason = (
            f"it would take the estimate past its limit of {FILE_LIMIT} input files"
        )
        return _Rows(None, reason, found)
    counted |= files
    if not opened:
        return _Rows(None, "")
    read: dict[Entry, EntryFooters] = {}
    for key, entry in found.entries.items():
        footers = read_entry_footers(entry)
        if footers.unreadable:
            table = footers.unreadable[0]
            return _Rows(None, f"{table.path} cannot be read: {table.reason}")
        read[key] = footers
    total = sum(footers.rows for footers in read.values())
    return _Rows(total, "", found, read)


def _nothing(reason: str) -> StepEstimateWire:
    """The estimate of a step that has no figure at all."""
    return StepEstimateWire(
        rows=None,
        memory_bytes=None,
        memory_source=None,
        memory_bound=None,
        memory_reason=reason,
        fit_seconds=None,
        apply_seconds=None,
        runtime_reason=reason,
        last_run=None,
    )


def _due_fit(ds: Dataset, planned: PlannedStep) -> _Fit:
    """Whether a run of the step would fit.

    A step that learns or saves state over its scope fits when its plan says that
    it fits again, or when it has no run yet. It also fits when its run holds no
    fit record and no entry. A run with entries and no record was fitted before
    the record existed, and loads the model it saved. A record is looked for where
    the run looks, in the linked datasets too.
    """
    if not (planned.fits or planned.scope_dependent):
        return _Fit(due=False)
    if planned.refit is not None or planned.run_id is None:
        return _Fit(due=True)
    try:
        for root in feature_run_roots(ds, planned.storage_name, planned.run_id):
            if read_fit_scope(root, strict=True) is not None:
                return _Fit(due=False)
    except (FitStateUnreadable, OSError, ValueError) as exc:
        # A record that is not UTF-8 raises a ValueError of the decoder.
        return _Fit(
            due=False, unreadable=_failure("its fit record cannot be read", exc)
        )
    coverage = planned.coverage
    return _Fit(due=not coverage.present and not coverage.covers_all)


def _memory_need(
    ds: Dataset,
    planned: PlannedStep,
    feature: Feature,
    inputs: _Rows,
    fit: _Fit,
) -> MemoryNeed | UnknownMemoryNeed:
    """What the step's feature says a run of the step needs, or why it is unknown."""
    if not isinstance(feature, NeedsMemory):
        return UnknownMemoryNeed(inputs.reason or f"{feature.name} has no formula")
    if fit.unreadable:
        return UnknownMemoryNeed(fit.unreadable)
    try:
        step = StepInput(
            fit_due=fit.due,
            several_inputs=views_of(feature) is not None
            or (feature.inputs.is_multi and not stacks_inputs(feature)),
            filtered=_filtered(planned),
            neighbor_rows=planned.spec.overlap_frames > 0,
            artifacts=_artifacts(ds, feature),
            input_table=lambda: _input_table(inputs),
            largest_entry=lambda: _largest_entry(inputs),
        )
        return feature.memory_need(step)
    except Exception as exc:
        return UnknownMemoryNeed(_failure("its memory cannot be worked out", exc))


def _filtered(planned: PlannedStep) -> bool:
    """Whether a frame or time filter narrows the rows of the step."""
    spec = planned.spec
    bounds = (
        spec.filter_start_frame,
        spec.filter_end_frame,
        spec.filter_start_time,
        spec.filter_end_time,
    )
    return any(bound is not None for bound in bounds)


def _artifacts(ds: Dataset, feature: Feature) -> dict[str, Path]:
    """The file of each params field of *feature* that names a pinned fit.

    Each is found as a run finds it, in a linked dataset too. A reference that no
    dataset answers is left out.
    """
    found: dict[str, Path] = {}
    for reference in fit_references(feature.params):
        root = fit_state_root(ds, reference)
        if root is None:
            continue
        path = (
            root
            if reference.pattern is None
            else resolve_artifact_file(
                reference.field, reference.feature, root, reference.pattern
            )
        )
        if path is not None:
            found[reference.field] = path
    return found


def _input_table(inputs: _Rows) -> tuple[FooterColumn, ...] | UnknownMemoryNeed:
    """The columns of one input file, which is read past the file limit too."""
    if inputs.found is None:
        return UnknownMemoryNeed(inputs.reason)
    first = min(inputs.found.entries)
    footers = read_entry_footers(inputs.found.entries[first])
    if footers.unreadable:
        table = footers.unreadable[0]
        return UnknownMemoryNeed(f"{table.path} cannot be read: {table.reason}")
    if footers.columns is None:
        return UnknownMemoryNeed("the columns of its input are not recorded")
    return footers.columns


def _largest_entry(inputs: _Rows) -> EntryTable | UnknownMemoryNeed:
    """The entry with the most rows of those still to compute."""
    if inputs.footers is None:
        return UnknownMemoryNeed(inputs.reason)
    footers = inputs.footers
    largest = footers[max(sorted(footers), key=lambda entry: footers[entry].rows)]
    if largest.columns is None:
        return UnknownMemoryNeed("the columns of its input are not recorded")
    return EntryTable(largest.rows, largest.columns)


def _memory_cautions(needs: Mapping[str, MemoryNeed]) -> tuple[Problem, ...]:
    """A caution for each step that needs more than its run would accept now."""
    if not needs:
        return ()
    _, available = usable_memory_bytes()
    cautions: list[Problem] = []
    for step_id, need in needs.items():
        if not exceeds_memory_share(need.n_bytes, available):
            continue
        amount = "at least" if need.bound == "at_least" else "about"
        message = (
            f"{need.what} would take {amount} {format_size(need.n_bytes)} at its "
            f"peak. The run refuses more than {MEMORY_SHARE:.0%} of the free "
            f"memory, and this machine has {format_size(available)} free now. "
            f"Another machine may have more. {need.advice}"
        )
        cautions.append(Problem(step_id, "memory", message))
    return tuple(cautions)


def _estimate(
    inputs: _Rows,
    found: LastRun | NoLastRun,
    fit: _Fit,
    need: MemoryNeed | UnknownMemoryNeed,
    *,
    compared: bool,
) -> StepEstimateWire:
    """The estimate of a step from its input rows, last run, fit and memory need.

    *compared* says whether the step's params could be compared with those of the
    last run.
    """
    calculated = need.n_bytes if isinstance(need, MemoryNeed) else None
    bound = need.bound if isinstance(need, MemoryNeed) else None
    memory_reason = need.because if isinstance(need, UnknownMemoryNeed) else ""
    if isinstance(found, NoLastRun):
        return StepEstimateWire(
            rows=inputs.rows,
            memory_bytes=calculated,
            memory_source=None if calculated is None else "calculated",
            memory_bound=bound,
            memory_reason=memory_reason,
            fit_seconds=None,
            apply_seconds=None,
            runtime_reason=_joined(inputs.reason, found.reason, fit.unreadable),
            last_run=None,
        )
    cost = found.cost
    fit_seconds = cost.fit_seconds if fit.due and cost.fit_seconds > 0 else None
    apply_seconds, apply_reason = _apply_seconds(inputs, found, compared=compared)
    # A fit time of 0 is not known: an attempt that fitted, was started again
    # under its id and only applied describes its last process.
    fit_reason = fit.unreadable
    if fit.due and fit_seconds is None:
        fit_reason = "the last run's log records no fit time"
    # The peak of an attempt that fitted may be that of the fit, and one of
    # several attempts did a part of the step.
    fitted_only_then = not fit.due and cost.fit_seconds > 0
    peak = (
        None
        if found.one_of_several or fitted_only_then
        else cost.peak_rss_bytes or None
    )
    source = None if peak is None else "measured"
    return StepEstimateWire(
        rows=inputs.rows,
        memory_bytes=peak if calculated is None else calculated,
        memory_source=source if calculated is None else "calculated",
        memory_bound=bound,
        memory_reason=memory_reason,
        fit_seconds=fit_seconds,
        apply_seconds=apply_seconds,
        runtime_reason=_joined(apply_reason, fit_reason),
        last_run=_last_run_wire(found, cost),
    )


def _joined(*reasons: str) -> str:
    """The reasons that are not empty, in one text."""
    return "; ".join(reason for reason in reasons if reason)


def _apply_seconds(
    inputs: _Rows, last: LastRun, *, compared: bool
) -> tuple[float | None, str]:
    """The time for the rows of *inputs* at the rate of *last*, or why it is unknown."""
    rows = inputs.rows
    cost = last.cost
    settings = ""
    if not last.same_params:
        if cost.params_digest is None:
            settings = "the last run's log records no settings"
        else:
            settings = OTHER_SETTINGS
    if rows is None:
        return None, _joined(inputs.reason, settings if compared else "")
    if settings:
        return None, settings
    rate = cost.rows_per_second
    if not cost.rows_measured or not rate:
        return None, "the last run measured no rows"
    if cost.rows_measured * 10 < rows:
        return None, "the last run computed fewer than a tenth of these rows"
    if last.one_of_several:
        reason = (
            "the last run may be one attempt of several, such as a task of a job array"
        )
        return None, reason
    return rows / rate, ""


def _last_run_wire(last: LastRun, cost: RunCost) -> LastRunWire:
    return LastRunWire(
        run_id=cost.run_id,
        finished_at=last.finished_at,
        same_params=last.same_params,
        rows=last.rows,
        wall_seconds=cost.wall_seconds or None,
        peak_rss_bytes=cost.peak_rss_bytes or None,
        workers=cost.workers or None,
        parallel_mode=cost.parallel_mode,
        machine=machine_text(cost.machine),
    )


def machine_text(facts: MachineFacts | None) -> str:
    """The processor's model and count, without the part that is unknown."""
    if facts is None:
        return ""
    count = facts.usable_cpus or facts.logical_cpus
    counted = f"{count} CPU" if count == 1 else f"{count} CPUs"
    parts = (facts.cpu_model, counted if count else "")
    return ", ".join(part for part in parts if part)


def _failure(what: str, exc: Exception) -> str:
    """The reason for *exc*, which says first what could not be done."""
    message = str(exc) or type(exc).__name__
    # The message of a KeyError is the key alone.
    if isinstance(exc, KeyError):
        message = f"{type(exc).__name__}: {message}"
    return f"{what}: {message}"

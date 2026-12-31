"""The rows, memory and time that the steps of a plan are expected to cost.

:func:`plan_estimates` answers for each step that still computes something. The
rows come from the footers of its input files, and the times and the measured
memory from the last run of the step (:mod:`~.last_run`). It reads a finished
plan, writes nothing and takes no lock. An input that is missing or broken gives
a reason and no error.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final

from mosaic.run_cost import RunCost

from .._views import feature_references
from ..definitions.loader import definition_ref_of
from ..definitions.scope import definition_scope
from ..input_size import footer_files, read_entry_footers
from ..params_facts import params_identity_digest
from ..parquet_reader import ParquetFooterMemo, memoized_footers
from ..resolve import resolve_references
from .input_size import step_entry_files
from .last_run import LastRun, LastRuns, NoLastRun, RunSearch
from .plan import asked_of
from .resolve import build_step_feature
from .step_preflight import emptied_parent_message, emptied_parents
from .wire import LastRunWire, Problem, StepEstimateWire

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset
    from mosaic.runlog import MachineFacts

    from ..types import Feature
    from .plan import Plan, PlannedStep

__all__ = ["FILE_LIMIT", "PlanEstimates", "machine_text", "plan_estimates"]

FILE_LIMIT: Final = 2000
"""The input files that one call reads the footers of."""

_NO_CALCULATION: Final = "no calculated memory"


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
    """The input rows of a step, or why they are unknown."""

    rows: int | None
    reason: str


def plan_estimates(
    ds: Dataset, plan: Plan, steps: Collection[str] | None = None
) -> PlanEstimates:
    """Estimate the rows, memory and time of the steps of *plan*.

    A step that is complete, bound, pinned, unread or emptied computes nothing
    and has no estimate. The input files and the run-logs are read within limits
    that are spent in plan order, so the estimate of a step does not depend on
    which steps are asked for.

    Args:
        ds: The dataset, which may be opened read-only.
        plan: The plan of a recipe over *ds*.
        steps: The ids of the steps to estimate, or ``None`` for every step.

    Returns:
        The estimates, in plan order.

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
                    ds, planned, plan, step.feature, counted, opened=asked
                )
            if asked:
                estimates[planned.step_id] = _estimate(
                    planned, inputs, last_runs.find(planned.step_id, digest)
                )
    return PlanEstimates(steps=estimates, cautions=())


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
            return f"the plan refuses it: {problem.message}"
    try:
        feature = build_step_feature(planned.spec)
    except Exception as exc:
        return _failure("its feature cannot be built", exc)
    # A run over its whole scope is recorded as a fit is, whether it learns or not.
    definition = definition_ref_of(type(feature))
    search = RunSearch(
        storage=planned.storage_name,
        version=feature.version,
        fits=planned.fits or planned.scope_dependent,
        definition=None if definition is None else definition.digest,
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
        opened: Whether the footers are read. A step that is not asked for has
            its files counted and no more.
    """
    emptied = emptied_parents(plan, planned)
    if emptied:
        return _Rows(None, emptied_parent_message(planned.step_id, emptied[0]))
    try:
        found = step_entry_files(ds, planned, asked_of(planned, plan), feature=feature)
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
        return _Rows(None, reason)
    counted |= files
    if not opened:
        return _Rows(None, "")
    total = 0
    for entry in found.entries.values():
        footers = read_entry_footers(entry)
        if footers.unreadable:
            table = footers.unreadable[0]
            return _Rows(None, f"{table.path} cannot be read: {table.reason}")
        total += footers.rows
    return _Rows(total, "")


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


def _estimate(
    planned: PlannedStep, inputs: _Rows, found: LastRun | NoLastRun
) -> StepEstimateWire:
    """The estimate of a step from its input rows and its last run."""
    memory_reason = inputs.reason or _NO_CALCULATION
    if isinstance(found, NoLastRun):
        return StepEstimateWire(
            rows=inputs.rows,
            memory_bytes=None,
            memory_source=None,
            memory_bound=None,
            memory_reason=memory_reason,
            fit_seconds=None,
            apply_seconds=None,
            runtime_reason=found.reason,
            last_run=None,
        )
    cost = found.cost
    fit_due = _fit_due(planned)
    fit_seconds = cost.fit_seconds if fit_due and cost.fit_seconds > 0 else None
    apply_seconds, apply_reason = _apply_seconds(inputs, found)
    # A fit time of 0 is not known: an attempt that fitted, was started again
    # under its id and only applied describes its last process.
    fit_reason = ""
    if fit_due and fit_seconds is None:
        fit_reason = "the last run's log records no fit time"
    runtime_reason = "; ".join(part for part in (apply_reason, fit_reason) if part)
    # The peak of an attempt that fitted may be that of the fit, and one of
    # several attempts did a part of the step.
    fitted_only_then = not fit_due and cost.fit_seconds > 0
    peak = (
        None
        if found.one_of_several or fitted_only_then
        else cost.peak_rss_bytes or None
    )
    return StepEstimateWire(
        rows=inputs.rows,
        memory_bytes=peak,
        memory_source=None if peak is None else "measured",
        memory_bound=None,
        memory_reason=memory_reason,
        fit_seconds=fit_seconds,
        apply_seconds=apply_seconds,
        runtime_reason=runtime_reason,
        last_run=_last_run_wire(found, cost),
    )


def _fit_due(planned: PlannedStep) -> bool:
    """Whether a run of the step would fit."""
    return (planned.fits or planned.scope_dependent) and not planned.coverage.present


def _apply_seconds(inputs: _Rows, last: LastRun) -> tuple[float | None, str]:
    """The time for the rows of *inputs* at the rate of *last*, or why it is unknown."""
    rows = inputs.rows
    if rows is None:
        return None, inputs.reason
    cost = last.cost
    if not last.same_params:
        if cost.params_digest is None:
            return None, "the last run's log records no settings"
        return None, "the last run had other settings"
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

"""The entries of a complete step whose own output check fails, and what a step asks for.

A feature may define ``check_output(meta, run_root)``, which says whether a cached
entry is still whole (a ``media`` feature checks the files its table names). A step
answers from the cache only while every covered entry passes. The step that runs
(``step.py``) and the report of a step's input size (``input_size.py``) both ask
:func:`asked_with_failing` what to compute, so the queue sizes the job that the
attempt runs.

The feature is built for the check only when its class defines a callable
``check_output``, and nothing here writes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..run import entries_failing_output_check
from .plan import PlannedStep, asked_of
from .resolve import build_step_feature, feature_class_for_slug

if TYPE_CHECKING:
    from collections.abc import Collection

    from mosaic.core.dataset import Dataset
    from mosaic.core.entry import Entry

    from .model import Request
    from .plan import Plan

__all__ = ["asked_with_failing", "step_failing_entries"]


def step_failing_entries(
    ds: Dataset,
    request: Request,
    planned: PlannedStep,
    excluded: Collection[Entry],
) -> frozenset[Entry]:
    """The covered entries of a feature step whose output fails the feature's check.

    Empty for an op step, a bound or pinned step (which serves its run and computes
    nothing), a step with no resolved run or no covered entry, and a feature whose
    class defines no callable ``check_output``. The feature is built, in the
    definition scope in force, only past that last test.

    Args:
        ds: The dataset whose run roots are read.
        request: The submission, whose bound and pinned steps are skipped.
        planned: The step.
        excluded: Entries the request has stopped attempting. They are never
            reported, even when they fail, because asking for them again would
            retry a render that failed every time.

    Returns:
        The failing entries.
    """
    if planned.kind == "op" or planned.step_id in request.stand_ins:
        return frozenset()
    entries = sorted(planned.coverage.covered - frozenset(excluded))
    if not entries or planned.run_id is None:
        return frozenset()
    feature_class = feature_class_for_slug(planned.spec.feature)
    if feature_class is None or not callable(
        getattr(feature_class, "check_output", None)
    ):
        return frozenset()
    return entries_failing_output_check(
        ds,
        build_step_feature(planned.spec),
        planned.storage_name,
        planned.run_id,
        entries,
    )


def asked_with_failing(
    planned: PlannedStep, plan: Plan, failing: frozenset[Entry]
) -> tuple[Entry, ...]:
    """What the step is asked to compute, with the entries that fail their check.

    A ``scope_dependent`` step is asked for its whole target whatever fails, since
    a narrower scope would be another run. A complete step of another kind is asked
    for its failing entries only, and an incomplete one for its missing entries and
    its failing ones.

    Args:
        planned: The step.
        plan: The plan holding it.
        failing: The step's failing entries, from :func:`step_failing_entries`.

    Returns:
        The entries in ``(group, sequence)`` order.
    """
    if not failing or planned.scope_dependent:
        return asked_of(planned, plan)
    if planned.is_complete:
        return tuple(sorted(failing))
    return tuple(sorted(set(asked_of(planned, plan)) | failing))

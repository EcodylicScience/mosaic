"""Which runs a request may pin its steps to, and when a pinned run is finished.

A pin (``Request.pins``) names a run of a step's planned storage that the step
then serves instead of executing. Only a step that fits over its scope
(``fits`` and ``scope_dependent``) is pinned: a template step, or a fitter such
as ``arhmm`` without a ``model``. A scope-free fitter reads the pinned run and
would label no new entry, and a fitter given a ``model`` fits nothing.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from mosaic.core.wording import and_listed

from ..index import feature_run_rows
from ..inventory.model import FeatureRunRef
from .model import COMPLETE_STATUSES, FeatureStepSpec
from .step_ids import bare_id_message, split_step_id, unknown_camera_hint
from ..refusal import StepRefused

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping

    from mosaic.core.dataset import Dataset
    from mosaic.core.json_value import JsonValue

    from ..inventory.model import AnyRecord, DatasetInventory
    from .model import Recipe
    from .plan import Plan

__all__ = ["pinned_run_complete", "refuse_unfitted_apply", "refuse_unusable_pins"]


def pinned_run_complete(record: AnyRecord | None) -> bool:
    """Whether a pinned run is finished, read off an unscoped inventory's record.

    The record's status is measured against the entries the run's invocations
    asked for (:func:`~mosaic.core.pipeline.inventory.scan.feature_run_target`),
    so a run fit on other sequences than a request's still reads complete.
    """
    return (
        record is not None
        and bool(record.finished_at)
        and record.status in COMPLETE_STATUSES
    )


def refuse_unusable_pins(
    ds: Dataset,
    recipe: Recipe,
    plan: Plan,
    pins: Mapping[str, str],
    *,
    inventory: DatasetInventory,
    applied: bool = False,
) -> None:
    """Refuse the first pin that names no fitted step or no finished run.

    Args:
        ds: The planned dataset.
        recipe: The recipe as written, which the pins name steps of.
        plan: The plan resolved with the pins.
        pins: The run id of each pinned step, keyed by step id.
        inventory: An unscoped inventory of the feature runs.
        applied: Whether *pins* are those that an apply took from the request it
            names, which recorded the run of each planned id. A pin of the recipe's id
            then names the run of the entries of one camera. Written by hand it is
            refused, because it can be meant for every camera.

    Raises:
        StepRefused: Named for the pin's step: ``pin_unknown_step`` for a key
            naming no feature step of *recipe*, or one that *plan* expands per
            camera and a caller pinned, ``pin_not_fitted`` for a step
            that does not fit over its scope, ``pin_run_missing`` for a run the
            step storage's index lacks, and ``pin_run_unfinished`` for a run
            that has not finished.
    """
    features = {step.id for step in recipe.steps if isinstance(step, FeatureStepSpec)}
    planned_features = {step.step_id for step in plan.steps if step.kind == "feature"}
    for step_id, run_id in sorted(pins.items()):
        if (
            step_id in features
            and step_id in plan.expansions
            and not (applied and step_id in planned_features)
        ):
            raise StepRefused(
                "pin_unknown_step",
                step_id,
                bare_id_message("pins", "pin", step_id, plan.expansions[step_id]),
                {"run_id": run_id},
            )
        if step_id not in planned_features:
            raise StepRefused(
                "pin_unknown_step",
                step_id,
                f"pins names step {step_id!r}, which is not a feature step of "
                f"this recipe{unknown_camera_hint(step_id, plan.expansions)}. Pin a "
                f"feature step by its id.",
                {"run_id": run_id},
            )
        planned = plan.step(step_id)
        if not (planned.fits and planned.scope_dependent):
            raise StepRefused(
                "pin_not_fitted",
                step_id,
                f"step {step_id!r} does not fit over its scope, so a pin has "
                f"nothing to keep: a pin names a template step, or a fitter such "
                f"as arhmm without a model. Leave {step_id!r} unpinned, and it "
                f"reads the runs above it.",
                {"run_id": run_id, "feature": planned.runs},
            )
        storage = planned.storage_name
        try:
            _ = feature_run_rows(ds, storage, run_id)
        except FileNotFoundError:
            raise StepRefused(
                "pin_run_missing",
                step_id,
                f"step {step_id!r} is pinned to run {run_id!r}, which the index of "
                f"{storage!r} does not hold. Pin a run that this step's storage "
                f"lists.",
                {"run_id": run_id, "storage": storage},
            ) from None
        if not pinned_run_complete(
            inventory.record(FeatureRunRef(name=storage, run_id=run_id))
        ):
            raise StepRefused(
                "pin_run_unfinished",
                step_id,
                f"step {step_id!r} is pinned to run {run_id!r} of {storage!r}, "
                f"which has not finished every entry it was asked for. Finish "
                f"the run, or pin one that has finished.",
                {"run_id": run_id, "storage": storage},
            )


def refuse_unfitted_apply(
    plan: Plan,
    applies_request_id: str,
    pins: Mapping[str, str],
    *,
    served: Collection[str],
) -> None:
    """Refuse an apply that plans a fit which the request it names did not make.

    A step per camera fits per camera, and a request fits the cameras of its own
    entries. A locked step of another camera would be fitted anew.

    Args:
        plan: The plan of the apply.
        applies_request_id: The request that the apply names.
        pins: The runs that the apply took from it, by planned id.
        served: The planned ids that run nothing: the pinned, the bound and the
            unread ones.

    Raises:
        StepRefused: ``apply_request_unfinished`` for the first such step.
    """
    locked = set(plan.locked)
    for planned in plan.steps:
        if (
            planned.step_id not in locked
            or not (planned.fits and planned.scope_dependent)
            or planned.step_id in served
            or planned.emptied
        ):
            continue
        step_id = planned.step_id
        base = split_step_id(step_id)[0]
        fitted = sorted(name for name in pins if split_step_id(name)[0] == base)
        made = (
            f", which fit {and_listed([repr(name) for name in fitted])}"
            if fitted
            else ""
        )
        listed: list[JsonValue] = [*fitted]
        raise StepRefused(
            "apply_request_unfinished",
            step_id,
            f"step {step_id!r} fits, and applies_request_id names request "
            f"{applies_request_id!r}{made} and recorded no fit of {step_id!r}. An "
            f"apply reuses a fit and makes none. Narrow the scope to the cameras that "
            f"the request fit, or submit without applies_request_id to fit again.",
            {
                "applies_request_id": applies_request_id,
                "step": step_id,
                "fitted": listed,
            },
        )

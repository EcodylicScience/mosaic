"""What a step's feature ancestors recorded producing, read from their run-logs.

Shared by the step that runs (``step.py``) and the report of a step's input size
(``input_size.py``), which plan the step against the same pinned parents.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from mosaic.runlog import RunLogSnapshot, read_run, run_log_dir

from .model import FeatureStepSpec
from ..generations import boot_seconds
from ..index_commit import attempt_mode_active
from ..refusal import StepRefused
from ..visibility import OS_VIEW, Observation, SharedView, wait_until
from .topo import ancestors_of, unread_steps

if TYPE_CHECKING:
    from mosaic.core.dataset import Dataset

    from .model import Recipe, Request

__all__ = ["pinned_parents"]


def pinned_parents(
    ds: Dataset,
    recipe: Recipe,
    request: Request,
    step_id: str,
    *,
    view: SharedView = OS_VIEW,
    clock: Callable[[], float] = boot_seconds,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, str]:
    """What each feature ancestor's attempt recorded producing.

    **Every ancestor, not only the immediate parents.** Identity chains: this
    step's identifier is a function of its parents', theirs of their parents',
    and so on. Planning an ancestor from a prediction while pinning a parent from
    a fact would give this step an identifier neither of them agrees with.

    A step the request binds or pins to a run is that run and stands for
    nothing above it, so neither it nor what is only above it is read
    (``cut``), and such a step pins nothing. Nor does a step that no step which
    runs reads (:func:`~.topo.unread_steps`): it computes nothing and so needs no
    identity from above.

    An ancestor with no run-log contributes nothing and is resolved normally --
    that is a step served from an earlier request's cache, which is the ordinary
    state of a partly built graph, not a fault. So does a finished cache hit that
    names no run, which is a step settled without computing. A process in attempt
    mode first waits for the log, up to the visibility limit, because a host that
    lags behind the share cannot tell a log that is not visible yet from one that
    does not exist, and would resolve another run than its parent recorded. The
    wait reads and writes nothing else.

    Args:
        ds: The dataset.
        recipe: The recipe of the request.
        request: The request, which names each step's attempt.
        step_id: The step whose ancestors are pinned.
        view: The file operations of this host's view of the mount.
        clock: The clock of the wait, in seconds.
        sleep: The pause between looks, in seconds.
    """
    if step_id in request.stand_ins or step_id in unread_steps(recipe, request.bind):
        return {}
    logs = run_log_dir(ds.base_dir)
    pinned: dict[str, str] = {}
    above = ancestors_of(recipe, step_id, cut=request.stand_ins) - {step_id}
    for ancestor in sorted(above):
        step = recipe.step(ancestor)
        if not isinstance(step, FeatureStepSpec):
            continue
        attempt = request.step_executions.get(ancestor, "")
        if not attempt:
            continue
        snapshot = _parent_log(logs, attempt, view, clock, sleep)
        if snapshot is None:
            continue
        if snapshot["run_id"]:
            pinned[ancestor] = snapshot["run_id"]
            continue
        if snapshot["cache_hit"] and snapshot["status"] == "finished":
            # Settled without a run, as a step with every entry left out is. There
            # is no identifier to pin, and it is resolved normally.
            continue
        raise StepRefused(
            "parent_unrecorded",
            step_id,
            f"step {ancestor!r} ran as attempt {attempt!r} and recorded no "
            f"identifier, so nothing below it can name what it produced. Its "
            f"run-log says {snapshot['status']!r}.",
            {"parent": ancestor, "parent_execution_id": attempt},
        )
    return pinned


def _parent_log(
    logs: Path,
    attempt: str,
    view: SharedView,
    clock: Callable[[], float],
    sleep: Callable[[float], None],
) -> RunLogSnapshot | None:
    """The run-log of *attempt*, waited for in attempt mode, or ``None`` if none shows."""
    snapshot = read_run(logs, attempt)
    if snapshot is not None or not attempt_mode_active():
        return snapshot

    def look() -> Observation[RunLogSnapshot | None]:
        seen = read_run(logs, attempt)
        return Observation(seen, seen is not None)

    return wait_until(
        look,
        what=f"the run-log of parent attempt {attempt}",
        progress=None,
        directories=(logs,),
        view=view,
        clock=clock,
        sleep=sleep,
    ).value

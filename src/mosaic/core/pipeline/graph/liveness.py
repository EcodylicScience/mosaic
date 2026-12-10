"""Whether a step attempt's process may still be running, as its rollup records it.

:func:`step_liveness` and :func:`may_still_run` apply the rule of
:mod:`~mosaic.core.pipeline.process_liveness` to one step's attempt in a rollup.
:func:`may_still_run` is the yes-or-no answer that refusals use. It keeps the
answer that mosaic gave before liveness existed for such a run-log: a process on
another host may still run, and a local attempt without a pid may not.

Importing this module imports pydantic and the standard library alone
(``tests/meta/test_status_imports.py``).
"""

from __future__ import annotations

import datetime
from typing import TYPE_CHECKING

from mosaic.runlog import AttemptLiveness

from ..process_liveness import (
    attempt_liveness as attempt_liveness,  # re-exported for API/tests
    is_local,
)

if TYPE_CHECKING:
    from .rollup import StepAttempt

__all__ = ["may_still_run", "step_liveness"]


def step_liveness(
    attempt: StepAttempt, *, now: datetime.datetime | None = None
) -> AttemptLiveness:
    """Return :func:`attempt_liveness` of one step's attempt in a rollup."""
    return attempt_liveness(
        status=attempt.status,
        host=attempt.host,
        pid=attempt.pid,
        started_at=attempt.started_at,
        heartbeat_at=attempt.heartbeat_at,
        boot_id=attempt.boot_id,
        pid_ns=attempt.pid_ns,
        liveness_interval=attempt.liveness_interval,
        now=now,
    )


def may_still_run(
    attempt: StepAttempt, *, now: datetime.datetime | None = None
) -> bool:
    """Return whether a step's attempt may still be running, for a refusal to act.

    ``alive`` may run. ``unknown`` may run on another host, which this process
    cannot check, and may not here, where an attempt without a pid has no process
    to wait for. ``dead`` and ``ended`` may not.
    """
    liveness = step_liveness(attempt, now=now)
    if liveness == "alive":
        return True
    return liveness == "unknown" and not is_local(attempt.host, attempt.pid_ns)

"""Driver leases written the way a running or a dead driver leaves them."""

from __future__ import annotations

import datetime
import os
import socket
from pathlib import Path

from mosaic.core.pipeline.graph import DriverLease, driver_lease_path


def write_driver_lease(
    base_dir: Path | str,
    request_id: str,
    *,
    stale: bool,
    pid: int = 0,
    step_id: str = "",
    step_pid: int = 0,
    host: str = "",
    gpu_wait_step: str = "",
    pid_ns: str = "",
    in_process: bool = False,
) -> DriverLease:
    """Write a lease for *request_id*, and return it.

    A stale lease was last refreshed an hour ago, and any other now. The lease
    names *pid*, or this process for 0. A lease refreshed now and naming an
    exited process is stale too, as a killed driver leaves it. *step_id* and
    *step_pid* name the step process that the lease's driver left running. The
    lease names *host*, or this host for ``""``, and *gpu_wait_step* as the step
    its driver waits to start for a card. It records *pid_ns* as its pid namespace,
    and none for ``""``, as a lease of an older release does. *in_process* says that
    the driver runs its steps in its own process.
    """
    refreshed = datetime.datetime.now(datetime.UTC)
    if stale:
        refreshed -= datetime.timedelta(hours=1)
    lease = DriverLease(
        request_id=request_id,
        host=host or socket.gethostname(),
        pid=pid or os.getpid(),
        started_at=refreshed.isoformat(),
        refreshed_at=refreshed.isoformat(),
        step_id=step_id,
        step_pid=step_pid,
        gpu_wait_step=gpu_wait_step,
        pid_ns=pid_ns,
        in_process=in_process,
    )
    path = driver_lease_path(base_dir, request_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_text(lease.model_dump_json(indent=2), encoding="utf-8")
    return lease

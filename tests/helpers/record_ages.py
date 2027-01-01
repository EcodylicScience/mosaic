"""Records of a dataset as a process left them some time ago, and no pid asked."""

from __future__ import annotations

import contextlib
import datetime
import json
import os
from collections.abc import Generator
from pathlib import Path

import psutil
import pytest

from mosaic.core.pipeline.graph import driver_lease_path
from mosaic.core.pipeline.graph.driver_lease import DriverLease
from mosaic.runlog import run_log_path

_STAMPS = ("t", "created_at")


def _earlier(stamp: str, seconds: float) -> str:
    moment = datetime.datetime.fromisoformat(stamp)
    return (moment - datetime.timedelta(seconds=seconds)).isoformat()


def age_run_log(base_dir: Path, execution_id: str, seconds: float) -> None:
    """Move every time that the run-log of *execution_id* records back by *seconds*."""
    path = run_log_path(base_dir, execution_id)
    lines: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        record: dict[str, object] = json.loads(line)
        for key in _STAMPS:
            stamp = record.get(key)
            if isinstance(stamp, str):
                record[key] = _earlier(stamp, seconds)
        lines.append(json.dumps(record))
    _ = path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def age_lease(base_dir: Path, request_id: str, seconds: float) -> None:
    """Move the times of the driver lease of *request_id* back by *seconds*."""
    path = driver_lease_path(base_dir, request_id)
    lease = DriverLease.model_validate_json(path.read_text(encoding="utf-8"))
    update = {
        "started_at": _earlier(lease.started_at, seconds),
        "refreshed_at": _earlier(lease.refreshed_at, seconds),
    }
    _ = path.write_text(lease.model_copy(update=update).model_dump_json(), "utf-8")


@contextlib.contextmanager
def no_process_asked() -> Generator[None]:
    """Fail on a signal, signal 0 included, or a look-up of another process's pid."""
    real = psutil.Process

    def kill(pid: int, signal_number: int) -> None:
        raise AssertionError(f"os.kill({pid}, {signal_number})")

    def process(pid: int | None = None) -> psutil.Process:
        if pid is not None and pid != os.getpid():
            raise AssertionError(f"psutil.Process({pid})")
        return real(pid)

    def exists(pid: int) -> bool:
        raise AssertionError(f"psutil.pid_exists({pid})")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(os, "kill", kill)
        patch.setattr(os, "killpg", kill)
        patch.setattr(psutil, "Process", process)
        patch.setattr(psutil, "pid_exists", exists)
        yield

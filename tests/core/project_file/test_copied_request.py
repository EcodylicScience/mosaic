"""A request that reads as running in an imported copy of its dataset.

The copy holds the run-logs and the driver lease of the original, whose pids name
processes of the original. A child process of the test stands in for the
original's job.
"""

from __future__ import annotations

import socket
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pytest

from mosaic.core.dataset import Dataset, open_dataset
from mosaic.core.pipeline.cancel import CannotSignal, RequestCancel, cancel_request
from mosaic.core.pipeline.graph import (
    DuplicateRequest,
    driver_lease_path,
    request_rollup,
    submit_request,
)
from mosaic.core.pipeline.graph.store import load_request
from mosaic.core.project_file import export_dataset, import_dataset
from mosaic.core.project_file import plan as planning
from mosaic.runlog import JsonlRunLog, read_run, run_log_dir, run_log_path
from tests.helpers import (
    CHILD_TIMEOUT_SECONDS,
    SLEEPER_COMMAND,
    SPEED_OF_CONVERTED_STEP,
    age_lease,
    age_run_log,
    calms21_dataset,
    converting_recipe,
    no_process_asked,
    write_driver_lease,
)

LONG_AGO = 3600.0
"""Seconds that put a record outside every liveness window."""


@pytest.fixture
def job() -> Iterator[subprocess.Popen[bytes]]:
    """A process of this computer that the copied records name."""
    process = subprocess.Popen([*SLEEPER_COMMAND, "600"], stdin=subprocess.DEVNULL)
    yield process
    process.kill()
    _ = process.wait(timeout=CHILD_TIMEOUT_SECONDS)


@dataclass(frozen=True)
class Copy:
    """An imported copy, its request, and the attempt of each of its steps."""

    ds: Dataset
    request_id: str
    steps: dict[str, str]

    def statuses(self) -> list[str]:
        logs = run_log_dir(self.ds.base_dir)
        snapshots = [read_run(logs, eid) for eid in self.steps.values()]
        return ["" if found is None else found["status"] for found in snapshots]

    def cancel(self) -> RequestCancel:
        """Cancel by the records, failing on a signal or a pid look-up."""
        with no_process_asked():
            return cancel_request(self.ds, self.request_id, record_only=True)


def _copied(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    pid: int,
    started: int,
    leased: bool,
    in_process: bool = False,
    host: str = "",
    interval: float = 60.0,
) -> Copy:
    """Export and import a dataset whose request reads as running.

    The first *started* steps have a run-log naming *pid*, and *leased* adds the
    lease of a driver that runs the first step. The export's check for a running
    job is switched off, as a copy made by other means carries such records.
    """
    ds = calms21_dataset(tmp_path / "ds", {"train": {"mouse": {"first": 40}}}, seed=3)
    recipe = converting_recipe(SPEED_OF_CONVERTED_STEP)
    request = submit_request(ds, recipe).request
    steps = dict(request.step_executions)
    for execution_id in list(steps.values())[:started]:
        with JsonlRunLog(run_log_path(ds.base_dir, execution_id), execution_id) as log:
            log.started(
                kind="feature",
                target="speed",
                host=host or socket.gethostname(),
                pid=pid,
                liveness_interval=interval,
            )
    if leased:
        _ = write_driver_lease(
            ds.base_dir,
            request.request_id,
            stale=False,
            pid=pid,
            host=host,
            step_id=next(iter(steps)),
            step_pid=pid,
            in_process=in_process,
        )

    def none_running(base: Path) -> list[tuple[str, str]]:
        return []

    monkeypatch.setattr(planning, "_running_jobs", none_running)
    file = tmp_path / "out.mosaic"
    _ = export_dataset(ds, file)
    result = import_dataset(file, tmp_path / "copy")
    assert result.running_requests == (request.request_id,)
    return Copy(open_dataset(result.manifest), request.request_id, steps)


def _age(copy: Copy) -> None:
    for execution_id in copy.steps.values():
        if run_log_path(copy.ds.base_dir, execution_id).exists():
            age_run_log(copy.ds.base_dir, execution_id, LONG_AGO)
    if driver_lease_path(copy.ds.base_dir, copy.request_id).exists():
        age_lease(copy.ds.base_dir, copy.request_id, LONG_AGO)


@pytest.mark.parametrize("started", [0, 1], ids=["unstarted", "started"])
@pytest.mark.parametrize(
    ("leased", "in_process"),
    [(False, False), (True, False), (True, True)],
    ids=["no_lease", "driver", "in_process"],
)
def test_a_copied_request_is_cancelled_without_touching_the_originals_job(
    started: int,
    leased: bool,
    in_process: bool,
    job: subprocess.Popen[bytes],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    copy = _copied(
        tmp_path,
        monkeypatch,
        pid=job.pid,
        started=started,
        leased=leased,
        in_process=in_process,
    )
    recipe = converting_recipe(SPEED_OF_CONVERTED_STEP)
    with pytest.raises(DuplicateRequest):
        _ = submit_request(copy.ds, recipe, refuse_duplicates=True)
    _age(copy)

    result = copy.cancel()

    assert (result.outcome, result.status) == ("recorded", "cancelled")
    assert copy.statuses() == ["cancelled"] * len(copy.steps)
    request = load_request(copy.ds.base_dir, copy.request_id)
    assert request_rollup(copy.ds.base_dir, request).status == "cancelled"
    assert job.poll() is None
    again = submit_request(copy.ds, recipe, refuse_duplicates=True)
    assert again.request.request_id != copy.request_id


@pytest.mark.parametrize("record", ["heartbeat", "lease"])
def test_a_copy_with_recent_records_is_refused_and_unchanged(
    record: str,
    job: subprocess.Popen[bytes],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    heartbeat = record == "heartbeat"
    copy = _copied(
        tmp_path,
        monkeypatch,
        pid=job.pid,
        started=int(heartbeat),
        leased=not heartbeat,
    )
    before = copy.statuses()

    with pytest.raises(CannotSignal, match="records are recent"):
        _ = copy.cancel()

    assert copy.statuses() == before
    assert job.poll() is None


def test_a_copied_step_without_a_heartbeat_is_accepted_at_once(
    job: subprocess.Popen[bytes],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    copy = _copied(
        tmp_path, monkeypatch, pid=job.pid, started=1, leased=False, interval=0.0
    )

    assert copy.cancel().status == "cancelled"
    assert job.poll() is None


def test_a_copy_of_records_of_another_host_is_cancelled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    process = subprocess.Popen([sys.executable, "-c", ""])
    _ = process.wait()
    copy = _copied(
        tmp_path,
        monkeypatch,
        pid=process.pid,
        started=1,
        leased=True,
        host="another-host.invalid",
    )
    with pytest.raises(CannotSignal):
        _ = copy.cancel()
    _age(copy)

    assert copy.cancel().status == "cancelled"

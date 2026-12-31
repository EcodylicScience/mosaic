"""One process runs an execution id at a time.

``job_context`` takes the process claim of its execution id,
``.mosaic/runs/<execution id>.process``, before it takes the dataset lock and
writes ``started``. A second process of a live id waits the liveness window,
holding no lock and writing no run-log line, and is then refused with
``execution_running``. A holder that is over is taken over through
``<execution id>.process.taken-<process>``, and the attempt that took the claim
takes its own entries back from the process before it.

The holders here are real processes, or markers written as a process left them.
The liveness interval is set to 0.05 s, so the window the wait lasts is 0.5 s.
"""

from __future__ import annotations

import datetime
import errno
import json
import os
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Generator
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pytest
from typer.testing import CliRunner

import mosaic.cli.run as cli_run
import mosaic.core.pipeline.job as job_module
from mosaic.cli import app
from mosaic.core.dataset import Dataset
from mosaic.core.pipeline import entry_claim, markers
from mosaic.core.pipeline.dataset_lock import DatasetLockHeld
from mosaic.core.pipeline.entry_claim import take_claim
from mosaic.core.pipeline.job import Cancelled, CancelToken, JobContext, job_context
from mosaic.core.pipeline.markers import (
    InflightMarker,
    current_boot_id,
    new_inflight,
    process_claim_name,
    read_inflight,
    take_over,
    write_inflight,
)
from mosaic.core.pipeline.process_liveness import (
    inflight_state,
    last_process_liveness,
)
from mosaic.core.pipeline.refusal import REFUSED_EXIT_CODE, Refusal
from mosaic.runlog import (
    DroppedEntry,
    now_iso,
    read_run_records,
    run_log_dir,
    run_log_path,
)
from tests.helpers import (
    child_environment,
    CHILD_TIMEOUT_SECONDS,
    FitControl,
    FittingFeature,
    add_track_sequences,
    enter_attempt_mode,
    exited_pid,
    execution_id,
    make_dataset,
    reconcile_holds_the_dataset_lock,
    unwaited_claim_reads,
    wait_for,
)


HERE: Final = socket.gethostname()
ELSEWHERE: Final = "node-elsewhere"
ELSEWHERE_BOOT: Final = "linux:elsewhere-boot"
ID: Final = execution_id(7)
CLAIM: Final = process_claim_name(ID)
INTERVAL: Final = 0.05
WINDOW: Final = 10 * INTERVAL
"""The liveness window of the tests: ten liveness intervals."""

runner = CliRunner()


@pytest.fixture(autouse=True)
def a_short_window(monkeypatch: pytest.MonkeyPatch) -> None:
    """Declare a liveness interval of 0.05 s and poll a held claim every 0.05 s."""
    monkeypatch.setenv("MOSAIC_LIVENESS_INTERVAL_SECONDS", str(INTERVAL))
    monkeypatch.setattr(job_module, "ENTRY_WAIT_POLL_SECONDS", 0.05)


@pytest.fixture
def ds(tmp_path: Path) -> Dataset:
    return make_dataset(tmp_path / "ds")


def _runs(ds: Dataset) -> Path:
    return run_log_dir(ds.base_dir)


def _claim_of(ds: Dataset) -> InflightMarker | None:
    return read_inflight(_runs(ds), claim_name=CLAIM)


def _tokens(ds: Dataset) -> list[Path]:
    return sorted(_runs(ds).glob(f"{CLAIM}.taken-*"))


def _run_log_lines(ds: Dataset) -> list[str]:
    """The lines of the run-log of the id, leaving out the holder's ``alive`` events."""
    path = run_log_path(ds.base_dir, ID)
    lines = path.read_text().splitlines() if path.exists() else []
    return [line for line in lines if json.loads(line)["ev"] != "alive"]


def _job(ds: Dataset, *, track: bool = True) -> AbstractContextManager[JobContext]:
    return job_context(ds, kind="feature", target="t", execution_id=ID, track=track)


_PROGRAM: Final = """
import sys
import time
from pathlib import Path

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.job import job_context
from mosaic.core.pipeline.refusal import Refusal

manifest, execution_id, outcome, go = sys.argv[1:5]
ds = Dataset(manifest_path=Path(manifest)).load()
try:
    with job_context(ds, kind="feature", target="t", execution_id=execution_id):
        Path(outcome).write_text("ran")
        while not Path(go).exists():
            time.sleep(0.02)
except Refusal as refusal:
    Path(outcome).write_text("refused " + refusal.reason)
"""
"""A process that runs the execution id until told to stop, or is refused."""


class _Process:
    """A process that runs ``job_context`` of the test's execution id."""

    def __init__(self, ds: Dataset, directory: Path, name: str) -> None:
        self.outcome: Path = directory / f"{name}.outcome"
        self.go: Path = directory / f"{name}.go"
        self.child: subprocess.Popen[bytes] = subprocess.Popen(
            [
                sys.executable,
                "-c",
                _PROGRAM,
                str(ds.manifest_path),
                ID,
                str(self.outcome),
                str(self.go),
            ],
            env=child_environment({}),
        )

    def result(self) -> str:
        """Wait until the process says what became of it, and return it."""
        wait_for(self.outcome.exists, CHILD_TIMEOUT_SECONDS, "the process said nothing")
        return self.outcome.read_text()

    def release(self) -> None:
        """Let the process leave its block, and wait for it to exit."""
        self.go.write_text("go")
        assert self.child.wait(timeout=CHILD_TIMEOUT_SECONDS) == 0


@pytest.fixture
def processes(tmp_path: Path) -> Generator[list[_Process]]:
    started: list[_Process] = []
    yield started
    for process in started:
        process.go.write_text("go")
        if process.child.poll() is None:
            _ = process.child.wait(timeout=CHILD_TIMEOUT_SECONDS)


def _start(
    ds: Dataset, tmp_path: Path, processes: list[_Process], name: str
) -> _Process:
    process = _Process(ds, tmp_path, name)
    processes.append(process)
    return process


def _peer(pid: int, *, host: str = HERE, boot_id: str | None = None) -> InflightMarker:
    """The claim of another process of the id, as that process wrote it."""
    marker = new_inflight(
        execution_id=ID, host=host, pid=pid, phase=None, idle_seconds=0.0
    )
    return marker.model_copy(
        update={
            "boot_id": current_boot_id() if boot_id is None else boot_id,
            "started_at": "2026-12-18T09:00:00+00:00",
        }
    )


def _write_claim(ds: Dataset, marker: InflightMarker) -> None:
    write_inflight(_runs(ds), marker, claim_name=CLAIM)


def test_two_processes_of_one_id_started_at_once_run_one_and_refuse_the_other(
    ds: Dataset, tmp_path: Path, processes: list[_Process]
) -> None:
    first = _start(ds, tmp_path, processes, "first")
    second = _start(ds, tmp_path, processes, "second")

    results = sorted([first.result(), second.result()])

    assert results == ["ran", "refused execution_running"]
    runner_ = first if first.outcome.read_text() == "ran" else second
    claim = _claim_of(ds)
    assert claim is not None and claim.pid == runner_.child.pid
    started = [line for line in _run_log_lines(ds) if '"ev": "started"' in line]
    assert len(started) == 1


def test_a_second_process_of_a_live_id_waits_the_window_then_refuses_having_written_nothing(
    ds: Dataset,
    tmp_path: Path,
    processes: list[_Process],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    holder = _start(ds, tmp_path, processes, "holder")
    assert holder.result() == "ran"
    lines = _run_log_lines(ds)
    locks: list[str] = []

    def no_dataset_lock(*args: object, **named: object) -> None:
        locks.append("taken")
        raise AssertionError("the refused process took the dataset lock")

    monkeypatch.setattr(job_module, "shared_dataset_lock", no_dataset_lock)
    waited = time.monotonic()
    with pytest.raises(Refusal) as refused:
        with _job(ds):
            pytest.fail("the second process ran")
    waited = time.monotonic() - waited

    assert refused.value.reason == "execution_running"
    assert refused.value.detail["execution_id"] == ID
    assert refused.value.detail["holder_pid"] == holder.child.pid
    assert waited >= WINDOW
    assert locks == []
    assert _run_log_lines(ds) == lines
    claim = _claim_of(ds)
    assert claim is not None and claim.pid == holder.child.pid
    assert _tokens(ds) == []


def test_a_process_claim_that_cannot_be_read_refuses_the_id_and_stays_on_disk(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    unwaited_claim_reads(monkeypatch)
    path = _runs(ds) / CLAIM
    path.parent.mkdir(parents=True, exist_ok=True)
    _ = path.write_text('{"execution_id": "HOLD')

    with pytest.raises(Refusal) as refused:
        with _job(ds):
            pytest.fail("the id ran beside a claim that could not be read")

    assert refused.value.reason == "execution_running"
    assert path.read_text() == '{"execution_id": "HOLD'
    assert _run_log_lines(ds) == []
    assert _tokens(ds) == []


def test_a_second_process_proceeds_when_the_live_one_ends_during_the_wait(
    ds: Dataset,
    tmp_path: Path,
    processes: list[_Process],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MOSAIC_LIVENESS_INTERVAL_SECONDS", "2")
    holder = _start(ds, tmp_path, processes, "holder")
    assert holder.result() == "ran"
    ran: list[int] = []

    def second() -> None:
        with _job(ds):
            claim = _claim_of(ds)
            assert claim is not None
            ran.append(claim.pid)

    thread = threading.Thread(target=second)
    thread.start()
    time.sleep(0.3)
    assert ran == []
    holder.release()
    thread.join(timeout=CHILD_TIMEOUT_SECONDS)

    assert ran == [os.getpid()]


_PAUSED_RELEASE: Final = """
import sys
import time
from pathlib import Path

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline import job, markers

manifest, execution_id, pause, paused, go = sys.argv[1:6]


def wait_here():
    Path(paused).write_text("paused")
    while not Path(go).exists():
        time.sleep(0.02)


read = job.read_inflight
create = markers.create_exclusive


def read_then_wait(*args, **named):
    held = read(*args, **named)
    wait_here()
    return held


def create_then_wait(path, text):
    created = create(path, text)
    if ".taken-" in path.name:
        wait_here()
    return created


ds = Dataset(manifest_path=Path(manifest)).load()
with job.job_context(ds, kind="feature", target="t", execution_id=execution_id):
    if pause == "read":
        job.read_inflight = read_then_wait
    else:
        markers.create_exclusive = create_then_wait
"""
"""A process that runs the execution id and stops inside the release of its claim.

It stops after it read the claim (``read``) or after it created a token for it
(``token``), until it is told to go on.
"""


class _PausedRelease:
    """A process whose attempt has ended and whose release waits at *pause*."""

    def __init__(self, ds: Dataset, directory: Path, pause: str) -> None:
        self._paused: Path = directory / "paused"
        self._go: Path = directory / "go"
        self.child: subprocess.Popen[bytes] = subprocess.Popen(
            [
                sys.executable,
                "-c",
                _PAUSED_RELEASE,
                str(ds.manifest_path),
                ID,
                pause,
                str(self._paused),
                str(self._go),
            ],
            env=child_environment({}),
        )

    def wait_until_paused(self) -> None:
        wait_for(
            lambda: self._paused.exists() or self.child.poll() is not None,
            CHILD_TIMEOUT_SECONDS,
            "the release never reached its pause",
        )
        assert self.child.poll() is None, "the process ended without pausing"

    def finish(self) -> int:
        """Let the release go on, and wait for the process to exit."""
        self._go.write_text("go")
        return self.child.wait(timeout=CHILD_TIMEOUT_SECONDS)


def test_a_release_leaves_the_claim_of_a_process_that_took_over_after_its_read(
    ds: Dataset, tmp_path: Path
) -> None:
    holder = _PausedRelease(ds, tmp_path, "read")
    try:
        holder.wait_until_paused()
        with _job(ds):
            taken = _claim_of(ds)
            assert taken is not None and taken.pid == os.getpid()

            assert holder.finish() == 0

            assert _claim_of(ds) == taken
        assert _claim_of(ds) is None
    finally:
        _ = holder.finish()


def test_a_claim_is_not_taken_over_between_the_check_and_the_delete_of_its_release(
    ds: Dataset, tmp_path: Path
) -> None:
    holder = _PausedRelease(ds, tmp_path, "token")
    mine = new_inflight(
        execution_id=ID, host=HERE, pid=os.getpid(), phase=None, idle_seconds=60.0
    )
    try:
        holder.wait_until_paused()
        held = _claim_of(ds)
        assert held is not None and held.pid == holder.child.pid
        state = inflight_state(
            held, work_dir=_runs(ds) / CLAIM, run_log_base=ds.base_dir, execution_id=ID
        )
        assert state == "orphaned"

        assert take_claim(ds, _runs(ds), mine, claim_name=CLAIM) == (False, held)
        assert _claim_of(ds) == held

        assert holder.finish() == 0
        assert _claim_of(ds) is None
        assert take_claim(ds, _runs(ds), mine, claim_name=CLAIM) == (True, None)
    finally:
        _ = holder.finish()


def test_a_resume_after_a_dead_process_takes_the_claim_over_and_proceeds(
    ds: Dataset,
) -> None:
    dead = _peer(exited_pid())
    _write_claim(ds, dead)

    with _job(ds):
        claim = _claim_of(ds)
        assert claim is not None
        assert claim.pid == os.getpid()
        assert len(_tokens(ds)) == 1

    assert _claim_of(ds) is None
    assert len(_tokens(ds)) == 2


def test_a_second_death_of_the_id_is_taken_through_a_token_of_its_own(
    ds: Dataset,
) -> None:
    for _ in range(2):
        _write_claim(ds, _peer(exited_pid()))
        with _job(ds):
            pass
        time.sleep(0.01)

    assert len(_tokens(ds)) == 4


def test_a_resumed_attempt_takes_back_an_entry_that_the_process_before_it_held(
    ds: Dataset, tmp_path: Path
) -> None:
    entry = tmp_path / "entry"
    entry.mkdir()
    before = _peer(4242, host=ELSEWHERE, boot_id=ELSEWHERE_BOOT).model_copy(
        update={
            "expires_at": (
                datetime.datetime.now(datetime.UTC) + datetime.timedelta(hours=1)
            ).isoformat()
        }
    )
    write_inflight(entry, before)
    mine = new_inflight(
        execution_id=ID, host=HERE, pid=os.getpid(), phase=None, idle_seconds=60.0
    )

    def state() -> str:
        return inflight_state(
            before, work_dir=entry, run_log_base=ds.base_dir, execution_id=ID
        )

    assert state() == "live"
    with _job(ds):
        assert state() == "dead"
        taken, _held = take_claim(ds, entry, mine)

        assert taken
        assert len(list(entry.glob(".mosaic-inflight.taken-*"))) == 1
        held = read_inflight(entry)
        assert held is not None and held.pid == os.getpid()


def test_a_held_dataset_lock_leaves_no_process_claim(ds: Dataset) -> None:
    with reconcile_holds_the_dataset_lock(ds.base_dir):
        with pytest.raises(DatasetLockHeld):
            with _job(ds):
                pytest.fail("the attempt ran beside a pass")

    assert _claim_of(ds) is None
    assert _run_log_lines(ds) == []


def test_the_claim_is_taken_before_started_and_released_when_the_block_raises(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[bool] = []
    original = job_module.shared_dataset_lock

    def lock(base_dir: Path, *, purpose: str) -> AbstractContextManager[None]:
        seen.append(_claim_of(ds) is not None and _run_log_lines(ds) == [])
        return original(base_dir, purpose=purpose)

    monkeypatch.setattr(job_module, "shared_dataset_lock", lock)
    with pytest.raises(RuntimeError, match="boom"):
        with _job(ds):
            raise RuntimeError("boom")

    assert seen == [True]
    assert _claim_of(ds) is None


def test_the_claim_is_released_at_the_end(ds: Dataset) -> None:
    with _job(ds):
        assert _claim_of(ds) is not None
        assert _tokens(ds) == []

    assert _claim_of(ds) is None
    assert len(_tokens(ds)) == 1


def test_a_taker_that_still_sees_a_released_claim_leaves_the_next_holder_its_own(
    ds: Dataset,
) -> None:
    with _job(ds):
        seen = _claim_of(ds)
        assert seen is not None

    with _job(ds):
        current = _claim_of(ds)
        assert (
            take_over(_runs(ds), seen, _peer(os.getpid() + 1), claim_name=CLAIM)
            == "live"
        )
        assert _claim_of(ds) == current


def test_a_release_whose_token_cannot_be_created_is_reported_and_keeps_the_claim(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def full(_path: Path, _text: str) -> bool:
        raise OSError(errno.ENOSPC, "no space left on device")

    with _job(ds):
        held = _claim_of(ds)
        monkeypatch.setattr(markers, "create_exclusive", full)

    assert "could not release the process claim" in capsys.readouterr().err
    assert _claim_of(ds) == held
    assert _tokens(ds) == []


def test_a_token_that_cannot_be_filled_without_hard_links_does_not_block_the_claim(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def full(fd: int, *_args: object, **_named: object) -> None:
        os.close(fd)
        raise OSError(errno.ENOSPC, "no space left on device")

    with monkeypatch.context() as patched:

        def no_hard_links(_source: Path, _target: Path) -> None:
            patched.setattr(os, "fdopen", full)
            raise OSError(errno.EOPNOTSUPP, "operation not supported")

        with _job(ds):
            held = _claim_of(ds)
            assert held is not None
            patched.setattr(os, "link", no_hard_links)

    assert "no space left on device" in capsys.readouterr().err
    assert _claim_of(ds) == held
    assert _tokens(ds) == []
    taker = _peer(os.getpid() + 1)
    assert take_over(_runs(ds), held, taker, claim_name=CLAIM) == "mine"


def test_an_interrupt_after_the_delete_of_a_release_spares_the_next_claim(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    unlink = Path.unlink
    following = _peer(os.getpid() + 1)

    def delete_then_interrupt(path: Path, missing_ok: bool = False) -> None:
        unlink(path, missing_ok=missing_ok)
        if path.name == CLAIM:
            _write_claim(ds, following)
            raise KeyboardInterrupt

    with monkeypatch.context() as patched:
        with pytest.raises(KeyboardInterrupt):
            with _job(ds):
                patched.setattr(Path, "unlink", delete_then_interrupt)

    assert _claim_of(ds) == following


def test_a_release_that_cannot_delete_the_claim_leaves_it_to_a_later_taker(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    unlink = Path.unlink

    def refuse_the_claim(path: Path, missing_ok: bool = False) -> None:
        if path.name == CLAIM:
            raise PermissionError(errno.EACCES, "permission denied")
        unlink(path, missing_ok=missing_ok)

    with monkeypatch.context() as patched:
        with _job(ds):
            held = _claim_of(ds)
            assert held is not None
            patched.setattr(Path, "unlink", refuse_the_claim)

    assert "could not release the process claim" in capsys.readouterr().err
    assert _claim_of(ds) == held
    assert _tokens(ds) == []
    taker = _peer(os.getpid() + 1)
    assert take_over(_runs(ds), held, taker, claim_name=CLAIM) == "mine"


def test_a_claim_that_another_process_took_is_left_to_it(ds: Dataset) -> None:
    taker = _peer(os.getpid() + 1)
    with _job(ds):
        write_inflight(_runs(ds), taker, claim_name=CLAIM)

    assert _claim_of(ds) == taker


def test_a_nested_context_of_the_same_id_uses_the_held_claim(ds: Dataset) -> None:
    started = time.monotonic()
    with _job(ds):
        outer = _claim_of(ds)
        with _job(ds):
            assert _claim_of(ds) == outer
        assert _claim_of(ds) == outer

    assert time.monotonic() - started < WINDOW
    assert _claim_of(ds) is None
    assert len(_tokens(ds)) == 1


def test_the_claim_stays_until_the_last_of_two_threads_of_one_id_exits(
    ds: Dataset,
) -> None:
    inside = [threading.Event(), threading.Event()]
    leave = [threading.Event(), threading.Event()]
    errors: list[BaseException] = []

    def run(index: int) -> None:
        try:
            with _job(ds):
                inside[index].set()
                assert leave[index].wait(CHILD_TIMEOUT_SECONDS)
        except BaseException as exc:
            errors.append(exc)

    first = threading.Thread(target=run, args=(0,))
    second = threading.Thread(target=run, args=(1,))
    first.start()
    assert inside[0].wait(CHILD_TIMEOUT_SECONDS)
    second.start()
    assert inside[1].wait(CHILD_TIMEOUT_SECONDS)
    leave[0].set()
    first.join(CHILD_TIMEOUT_SECONDS)
    claim_while_second_runs = _claim_of(ds)
    leave[1].set()
    second.join(CHILD_TIMEOUT_SECONDS)

    assert errors == []
    assert claim_while_second_runs is not None
    assert claim_while_second_runs.pid == os.getpid()
    assert _claim_of(ds) is None
    assert len(_tokens(ds)) == 1


def test_two_threads_entering_one_id_together_both_run_under_one_claim(
    ds: Dataset,
) -> None:
    together = threading.Barrier(2, timeout=CHILD_TIMEOUT_SECONDS)
    entered = threading.Barrier(2, timeout=CHILD_TIMEOUT_SECONDS)
    errors: list[BaseException] = []

    def run() -> None:
        try:
            together.wait()
            with _job(ds):
                entered.wait()
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=run) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(CHILD_TIMEOUT_SECONDS)

    assert errors == []
    assert _claim_of(ds) is None


def _failing_poll(
    monkeypatch: pytest.MonkeyPatch, error: OSError, *, after: int
) -> list[int]:
    """Make the take of the claim raise *error* once *after* takes have gone by."""
    real = job_module.take_claim
    takes: list[int] = []

    def take(
        dataset: Dataset, work_dir: Path, marker: InflightMarker, *, claim_name: str
    ) -> tuple[bool, InflightMarker | None]:
        takes.append(len(takes))
        if len(takes) > after:
            raise error
        return real(dataset, work_dir, marker, claim_name=claim_name)

    monkeypatch.setattr(job_module, "take_claim", take)
    return takes


_ERRORS: Final = [
    OSError(errno.EIO, "input/output error"),
    OSError(errno.ESTALE, "stale file handle"),
    PermissionError(errno.EACCES, "permission denied"),
    OSError(errno.EROFS, "read-only file system"),
]


@pytest.mark.parametrize("error", _ERRORS, ids=lambda error: type(error).__name__)
def test_an_error_after_a_live_holder_was_seen_never_runs_the_attempt_untracked(
    ds: Dataset,
    tmp_path: Path,
    processes: list[_Process],
    monkeypatch: pytest.MonkeyPatch,
    error: OSError,
) -> None:
    holder = _start(ds, tmp_path, processes, "holder")
    assert holder.result() == "ran"
    lines = _run_log_lines(ds)
    _ = _failing_poll(monkeypatch, error, after=1)
    ran: list[str] = []

    with pytest.raises(OSError) as raised:
        with _job(ds):
            ran.append("ran")

    assert raised.value is error
    assert ran == []
    assert _run_log_lines(ds) == lines
    claim = _claim_of(ds)
    assert claim is not None and claim.pid == holder.child.pid


@pytest.mark.parametrize(
    "error", [_ERRORS[0], _ERRORS[1]], ids=lambda error: error.strerror or ""
)
def test_a_failure_to_take_the_claim_other_than_an_unwritable_directory_propagates(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch, error: OSError
) -> None:
    _ = _failing_poll(monkeypatch, error, after=0)
    ran: list[str] = []

    with pytest.raises(OSError) as raised:
        with _job(ds):
            ran.append("ran")

    assert raised.value is error
    assert ran == []


@pytest.mark.parametrize("error", _ERRORS[2:], ids=lambda error: type(error).__name__)
def test_an_unwritable_run_log_directory_runs_the_attempt_untracked_with_a_note(
    ds: Dataset,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    error: OSError,
) -> None:
    _ = _failing_poll(monkeypatch, error, after=0)
    ran: list[str] = []

    with _job(ds) as ctx:
        ran.append("ran")
        assert ctx.run_log is None

    assert ran == ["ran"]
    assert "could not take the process claim" in capsys.readouterr().err
    assert _claim_of(ds) is None


def test_an_untracked_context_takes_no_process_claim_and_is_not_refused(
    ds: Dataset, processes: list[_Process], tmp_path: Path
) -> None:
    holder = _start(ds, tmp_path, processes, "holder")
    assert holder.result() == "ran"

    with _job(ds, track=False):
        claim = _claim_of(ds)
        assert claim is not None and claim.pid == holder.child.pid


def test_an_untracked_context_leaves_no_claim(ds: Dataset) -> None:
    with _job(ds, track=False):
        assert not (_runs(ds) / CLAIM).exists()

    assert not (_runs(ds) / CLAIM).exists()


def test_a_context_after_the_first_ended_takes_and_releases_the_claim_again(
    ds: Dataset,
) -> None:
    with _job(ds):
        assert _claim_of(ds) is not None
    assert _claim_of(ds) is None

    with _job(ds):
        assert _claim_of(ds) is not None

    assert _claim_of(ds) is None


def test_a_claim_that_names_this_process_from_an_earlier_run_is_taken_not_nested(
    ds: Dataset,
) -> None:
    """A container restarted in its pod has its dead predecessor's host, pid and boot."""
    predecessor = _peer(os.getpid())
    _write_claim(ds, predecessor)

    with _job(ds):
        claim = _claim_of(ds)
        assert claim is not None
        assert claim.started_at != predecessor.started_at

    assert _claim_of(ds) is None


def test_a_claim_that_this_process_loses_is_reported_on_standard_error(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(entry_claim, "INFLIGHT_REFRESH_SECONDS", 0.05)
    taker = _peer(os.getpid() + 1)
    seen: list[str] = []

    def reported() -> bool:
        seen.append(capsys.readouterr().err)
        return "lost the process claim" in "".join(seen)

    with _job(ds):
        holder = _claim_of(ds)
        assert holder is not None
        assert take_over(_runs(ds), holder, taker, claim_name=CLAIM) == "mine"
        wait_for(reported, 5.0, "the lost claim was never reported")

    assert _claim_of(ds) == taker


def _taker_begins(ds: Dataset) -> InflightMarker:
    """Let another process of the id take the process claim and write its ``started``.

    The taker takes it through a token, as a process that read the holder dead does.

    Returns:
        The taker's claim, which now stands.
    """
    holder = _claim_of(ds)
    assert holder is not None
    taker = _peer(4242, host=ELSEWHERE, boot_id=ELSEWHERE_BOOT).model_copy(
        update={"started_at": now_iso()}
    )
    assert take_over(_runs(ds), holder, taker, claim_name=CLAIM) == "mine"
    started = {
        "t": now_iso(),
        "ev": "started",
        "kind": "feature",
        "target": "t",
        "owner": "",
        "host": ELSEWHERE,
        "pid": taker.pid,
        "created_at": taker.started_at,
        "boot_id": ELSEWHERE_BOOT,
        "liveness_interval": 60.0,
    }
    with run_log_path(ds.base_dir, ID).open("a", encoding="utf-8") as handle:
        _ = handle.write(json.dumps(started) + "\n")
    return taker


def _run_log_text(ds: Dataset) -> str:
    return run_log_path(ds.base_dir, ID).read_text()


def _the_loss_is_seen(ctx: JobContext) -> None:
    wait_for(ctx.cancel_token.is_cancelled, 5.0, "the lost claim never stopped it")


@pytest.fixture
def a_quick_timer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(entry_claim, "INFLIGHT_REFRESH_SECONDS", 0.05)


@pytest.mark.usefixtures("a_quick_timer")
@pytest.mark.parametrize("ending", ["finished", "cancelled", "failed"])
def test_a_process_that_lost_its_claim_writes_no_line_after_it_and_no_terminal(
    ds: Dataset, ending: str
) -> None:
    """Its ``alive`` lines mask the taker's death and its terminal reads the taker ended."""
    seen: list[str] = []

    def run() -> None:
        with _job(ds) as ctx:
            _ = _taker_begins(ds)
            _the_loss_is_seen(ctx)
            seen.append(_run_log_text(ds))
            time.sleep(5 * INTERVAL)
            if ending == "cancelled":
                ctx.cancel_token.raise_if_cancelled()
            if ending == "failed":
                raise RuntimeError("the tool failed")

    if ending == "finished":
        run()
    else:
        with pytest.raises(Cancelled if ending == "cancelled" else RuntimeError):
            run()

    assert _run_log_text(ds) == seen[0]
    verdict = last_process_liveness(
        ID,
        read_run_records(_runs(ds), ID),
        now=datetime.datetime.now(datetime.UTC),
    )
    assert verdict == "alive"


@pytest.mark.usefixtures("a_quick_timer")
def test_a_process_that_lost_its_claim_stops_before_its_next_entry(
    ds: Dataset,
) -> None:
    reached: list[int] = []
    with pytest.raises(Cancelled):
        with _job(ds) as ctx:
            for entry in range(1000):
                ctx.cancel_token.raise_if_cancelled()
                reached.append(entry)
                if entry == 2:
                    _ = _taker_begins(ds)
                    _the_loss_is_seen(ctx)

    assert reached == [0, 1, 2]
    taker = _claim_of(ds)
    assert taker is not None and taker.pid == 4242


@dataclass(frozen=True)
class _Committed:
    """What a commit that finished reports to the attempt that ran it."""

    status: str = "finished"
    reason: str | None = None
    refusal: Refusal | None = None
    entries_dropped: tuple[DroppedEntry, ...] = ()


@pytest.mark.usefixtures("a_quick_timer")
@pytest.mark.parametrize("lost", [False, True], ids=["kept", "lost"])
def test_a_process_that_lost_its_claim_does_not_commit_its_own_rows(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch, lost: bool
) -> None:
    """The taker owns the batch of the id from its claim on."""
    _ = enter_attempt_mode(monkeypatch, ID)
    committed: list[str] = []

    def commit_own(
        _ds: Dataset, _execution_id: str, _rows_final: dict[str, int], /
    ) -> _Committed:
        committed.append(ID)
        return _Committed()

    with pytest.raises(Cancelled) if lost else nullcontext():
        with job_context(
            ds,
            kind="feature",
            target="t",
            execution_id=ID,
            commit_own=commit_own,
        ) as ctx:
            if lost:
                _ = _taker_begins(ds)
                _the_loss_is_seen(ctx)
                ctx.cancel_token.raise_if_cancelled()

    assert committed == ([] if lost else [ID])


@pytest.mark.usefixtures("a_quick_timer")
def test_a_context_entered_after_the_loss_is_stopped_and_writes_nothing(
    ds: Dataset,
) -> None:
    with _job(ds) as outer:
        _ = _taker_begins(ds)
        _the_loss_is_seen(outer)
        before = _run_log_text(ds)
        with _job(ds) as inner:
            assert inner.cancel_token.is_cancelled()

    assert _run_log_text(ds) == before


@pytest.mark.usefixtures("a_quick_timer")
def test_a_process_that_keeps_its_claim_keeps_running_and_ends_its_attempt(
    ds: Dataset,
) -> None:
    with _job(ds) as ctx:
        time.sleep(10 * 0.05)
        assert not ctx.cancel_token.is_cancelled()

    events = [json.loads(line)["ev"] for line in _run_log_text(ds).splitlines()]
    assert events[0] == "started" and events[-1] == "finished"


def test_the_claim_lasts_the_liveness_window_and_a_timer_keeps_it(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(entry_claim, "INFLIGHT_REFRESH_SECONDS", 0.05)
    monkeypatch.setenv("MOSAIC_LIVENESS_INTERVAL_SECONDS", "6")
    window = 60.0

    def left() -> float:
        claim = _claim_of(ds)
        assert claim is not None
        expires = datetime.datetime.fromisoformat(claim.expires_at)
        return (expires - datetime.datetime.now(datetime.UTC)).total_seconds()

    with _job(ds):
        assert 0 < left() <= window
        stamped = _claim_of(ds)
        assert stamped is not None
        wait_for(lambda: _claim_of(ds) != stamped, 5.0, "the timer never refreshed")
        assert 0 < left() <= window


def test_a_claim_left_on_another_host_before_started_lapses_within_the_wait(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A process killed after it claimed and before it wrote ``started``.

    On another host with no run-log of the id, its claim is judged by its expiry,
    so the expiry has to lie inside the window that a second process waits.
    """
    monkeypatch.setenv("MOSAIC_LIVENESS_INTERVAL_SECONDS", "0.5")
    killed = _peer(4242, host=ELSEWHERE, boot_id=ELSEWHERE_BOOT).model_copy(
        update={
            "expires_at": (
                datetime.datetime.now(datetime.UTC) + datetime.timedelta(seconds=1)
            ).isoformat()
        }
    )
    _write_claim(ds, killed)

    waited = time.monotonic()
    with _job(ds):
        claim = _claim_of(ds)
        assert claim is not None and claim.pid == os.getpid()
    waited = time.monotonic() - waited

    assert 0.5 < waited < 5.0
    assert len(_tokens(ds)) == 2


def test_a_cancel_ends_the_wait_and_writes_nothing(
    ds: Dataset, processes: list[_Process], tmp_path: Path
) -> None:
    holder = _start(ds, tmp_path, processes, "holder")
    assert holder.result() == "ran"
    lines = _run_log_lines(ds)
    token = CancelToken()
    token.cancel()

    with pytest.raises(Cancelled):
        with job_context(
            ds, kind="feature", target="t", execution_id=ID, cancel_token=token
        ):
            pytest.fail("the cancelled process ran")

    assert _run_log_lines(ds) == lines


def _feature_command(ds: Dataset, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    add_track_sequences(ds, "seq_a")
    feature = FittingFeature(FitControl())

    def build_feature(*_args: object, **_kwargs: object) -> FittingFeature:
        return feature

    monkeypatch.setattr(cli_run, "build_feature", build_feature)
    return [
        "run",
        "--feature",
        feature.name,
        "-m",
        str(ds.manifest_path),
        "--execution-id",
        ID,
    ]


def test_mosaic_run_refuses_a_live_execution_id_with_exit_65_on_stderr_and_in_json(
    ds: Dataset,
    tmp_path: Path,
    processes: list[_Process],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    command = _feature_command(ds, monkeypatch)
    holder = _start(ds, tmp_path, processes, "holder")
    assert holder.result() == "ran"
    lines = _run_log_lines(ds)

    plain = runner.invoke(app, command)
    as_json = runner.invoke(app, [*command, "--json"])

    assert plain.exit_code == REFUSED_EXIT_CODE
    assert "[mosaic] refused (execution_running)" in plain.stderr
    assert "Traceback" not in plain.stderr
    assert as_json.exit_code == REFUSED_EXIT_CODE
    payload = json.loads(as_json.stdout)
    assert payload["status"] == "refused"
    assert payload["reason"] == "execution_running"
    assert payload["detail"]["holder_pid"] == holder.child.pid
    assert _run_log_lines(ds) == lines


def test_mosaic_run_exits_1_with_one_line_when_the_claim_cannot_be_taken(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    command = _feature_command(ds, monkeypatch)
    _ = _failing_poll(monkeypatch, OSError(errno.EIO, "input/output error"), after=0)

    result = runner.invoke(app, command)

    assert result.exit_code == 1
    assert "Traceback" not in result.stderr
    failure = [line for line in result.stderr.splitlines() if "input/output" in line]
    assert failure == ["[mosaic] OSError: [Errno 5] input/output error"]
    assert _run_log_lines(ds) == []


def test_mosaic_run_lets_the_traceback_through_for_an_error_after_the_attempt_began(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    command = _feature_command(ds, monkeypatch)
    error = OSError(errno.EIO, "input/output error")

    def run_that_fails_after_started(*_args: object, **_kwargs: object) -> None:
        with _job(ds):
            raise error

    monkeypatch.setattr(
        "mosaic.core.pipeline.run.run_feature", run_that_fails_after_started
    )

    result = runner.invoke(app, command)

    assert result.exit_code == 1
    assert result.exception is error
    assert "[mosaic] OSError" not in result.stderr

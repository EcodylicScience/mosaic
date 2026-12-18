"""A commit's claim names the commit run-log and is judged by process.

The claim on a batch's commit names ``commit_execution_id(batch)``, the
execution id of the commit run-log, so the liveness rules can read that run-log
for a holder. A commit that is killed and one that starts again share the id,
and each names its own process, so the restart never reads the killed commit's
claim as its own.

A killed commit is simulated as it is left: the commit claims the batch, its
job never starts, and the marker that it wrote is put back under the name of a
process that is gone. The commit run-log is written line by line, with times
before the present, so each boundary of the liveness window is exact.
"""

from __future__ import annotations

import datetime
import os
import socket
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pytest

import mosaic.core.pipeline.commit as commit_module
from mosaic.core.dataset import Dataset
from mosaic.core.pipeline import process_liveness
from mosaic.core.pipeline.commit import commit_claim_directory
from mosaic.core.pipeline.index_commit import forget_pending, read_index_frame
from mosaic.core.pipeline.markers import (
    InflightMarker,
    current_boot_id,
    process_claim_name,
    read_inflight,
    write_inflight,
)
from mosaic.core.pipeline.visibility import VISIBILITY_LIMIT_VARIABLE
from mosaic.runlog import LIVENESS_STALE_INTERVALS, commit_execution_id
from tests.helpers import (
    BATCH,
    INDEX_NAME,
    LONG_AGO,
    Killed,
    WrittenAttempt,
    commit,
    execution_id,
    exited_pid,
    key_append,
    make_dataset,
    write_attempt,
    write_run_log,
)

pytestmark = pytest.mark.usefixtures("on_a_local_disk")

HERE: Final = socket.gethostname()
ELSEWHERE: Final = "node-elsewhere"
ELSEWHERE_BOOT: Final = "linux:elsewhere-boot"
INTERVAL: Final = 60.0
WINDOW: Final = LIVENESS_STALE_INTERVALS * INTERVAL
LIMIT: Final = 30.0
COMMIT: Final = commit_execution_id(BATCH)


@pytest.fixture(autouse=True)
def a_short_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Set a visibility limit that a stepped clock passes in a few sleeps."""
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, str(LIMIT))


@pytest.fixture(autouse=True)
def no_held_records() -> None:
    forget_pending()


@pytest.fixture
def ds(tmp_path: Path) -> Dataset:
    return make_dataset(tmp_path)


class _Clock:
    """The monotonic clock of the unchanged-marker rule, set by the test."""

    def __init__(self) -> None:
        self.seconds = 5000.0

    def __call__(self) -> float:
        return self.seconds


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    clock = _Clock()
    monkeypatch.setattr(process_liveness, "monotonic", clock)
    return clock


@dataclass(frozen=True, slots=True)
class _Process:
    """The process that a killed commit's claim and run-log name."""

    host: str
    pid: int
    boot_id: str


def _on_another_host(pid: int = 4242) -> _Process:
    return _Process(ELSEWHERE, pid, ELSEWHERE_BOOT)


def _ago(seconds: float) -> str:
    moment = datetime.datetime.now(datetime.UTC) - datetime.timedelta(seconds=seconds)
    return moment.isoformat()


def _started(process: _Process, at: str) -> dict[str, object]:
    return {
        "t": at,
        "ev": "started",
        "kind": "commit",
        "target": BATCH,
        "owner": "",
        "host": process.host,
        "pid": process.pid,
        "created_at": at,
        "boot_id": process.boot_id,
        "liveness_interval": INTERVAL,
    }


def _line(event: str, at: str) -> dict[str, object]:
    return {"t": at, "ev": event}


def _written(ds: Dataset) -> WrittenAttempt:
    return write_attempt(
        ds.base_dir, BATCH, execution_id(1), [key_append(INDEX_NAME, "a")], at=LONG_AGO
    )


def _marker_directory(ds: Dataset) -> Path:
    return commit_claim_directory(ds.base_dir, BATCH)


def _killed_commit(
    ds: Dataset,
    monkeypatch: pytest.MonkeyPatch,
    written: WrittenAttempt,
    process: _Process,
    *,
    lines: Sequence[dict[str, object]] = (),
    expires_at: str | None = None,
) -> InflightMarker:
    """Run a commit that takes the claim and is killed before its job starts.

    The claim that the commit wrote is put back as *process* left it, and
    *lines* are appended to the commit run-log.

    Returns:
        The claim as the commit wrote it.
    """
    seen: list[InflightMarker] = []

    def killed(*args: object, **named: object) -> None:
        marker = read_inflight(_marker_directory(ds))
        assert marker is not None
        seen.append(marker)
        raise Killed

    with monkeypatch.context() as patch:
        patch.setattr(commit_module, "job_context", killed)
        with pytest.raises(Killed):
            _ = commit(ds, [written])
    assert len(seen) == 1, "the commit did not take the claim"
    left = seen[0].model_copy(
        update={
            "host": process.host,
            "pid": process.pid,
            "boot_id": process.boot_id,
            **({} if expires_at is None else {"expires_at": expires_at}),
        }
    )
    write_inflight(_marker_directory(ds), left)
    if lines:
        _ = write_run_log(ds.base_dir, COMMIT, lines)
    return seen[0]


def _with_process_claim(ds: Dataset, left: InflightMarker) -> None:
    """Leave the process claim of the commit's id beside the batch claim, as the
    killed commit's job held it."""
    write_inflight(
        ds.base_dir / ".mosaic" / "runs", left, claim_name=process_claim_name(COMMIT)
    )


def _keys(ds: Dataset) -> list[str]:
    frame = read_index_frame(ds.base_dir / INDEX_NAME)
    return [str(key) for key in frame["key"]]


def _restart_finishes(ds: Dataset, written: WrittenAttempt) -> None:
    ran = commit(ds, [written])

    assert ran.outcome.status == "finished"
    assert _keys(ds) == ["a"]


def _restart_is_held(ds: Dataset, written: WrittenAttempt) -> None:
    ran = commit(ds, [written])

    assert ran.outcome.status == "held"
    assert ran.outcome.reason == "commit_held"
    assert not (ds.base_dir / INDEX_NAME).exists()


# --- the claim's name ------------------------------------------------------


def test_the_claim_names_the_commit_run_log_and_this_process(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    written = _written(ds)

    marker = _killed_commit(ds, monkeypatch, written, _on_another_host())

    assert marker.execution_id == COMMIT
    assert marker.pid == os.getpid()
    assert marker.boot_id == current_boot_id()


# --- a killed commit's restart ---------------------------------------------


def test_a_killed_commit_is_taken_at_once_by_its_restart_on_the_same_host(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    written = _written(ds)
    gone = _Process(HERE, exited_pid(), current_boot_id())
    _ = _killed_commit(
        ds,
        monkeypatch,
        written,
        gone,
        lines=[_started(gone, _ago(5)), _line("alive", _ago(1))],
    )

    _restart_finishes(ds, written)


def test_a_commit_on_this_host_whose_process_runs_is_not_taken(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    written = _written(ds)
    running = _Process(HERE, os.getppid(), current_boot_id())
    _ = _killed_commit(
        ds,
        monkeypatch,
        written,
        running,
        lines=[_started(running, _ago(5)), _line("alive", _ago(1))],
        expires_at=_ago(3600),
    )

    _restart_is_held(ds, written)


def test_a_commit_on_another_host_is_taken_after_its_last_line_is_a_window_old(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    written = _written(ds)
    process = _on_another_host()
    _ = _killed_commit(
        ds,
        monkeypatch,
        written,
        process,
        lines=[
            _started(process, _ago(WINDOW + 3600)),
            _line("alive", _ago(WINDOW + 30)),
        ],
    )

    _restart_finishes(ds, written)


def test_a_commit_on_another_host_is_not_taken_before_its_last_line_is_a_window_old(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    written = _written(ds)
    process = _on_another_host()
    _ = _killed_commit(
        ds,
        monkeypatch,
        written,
        process,
        lines=[
            _started(process, _ago(WINDOW + 3600)),
            _line("alive", _ago(WINDOW - 30)),
        ],
    )

    _restart_is_held(ds, written)


def test_a_commit_on_another_host_that_is_alive_is_held_past_its_claim_expiry(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    written = _written(ds)
    process = _on_another_host()
    _ = _killed_commit(
        ds,
        monkeypatch,
        written,
        process,
        lines=[_started(process, _ago(3600)), _line("alive", _ago(10))],
        expires_at=_ago(3600),
    )

    _restart_is_held(ds, written)


# --- the process claim of the killed commit's job --------------------------


def test_a_restart_takes_the_process_claim_a_killed_commit_left_on_the_same_host(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    written = _written(ds)
    gone = _Process(HERE, exited_pid(), current_boot_id())
    left = _killed_commit(
        ds,
        monkeypatch,
        written,
        gone,
        lines=[_started(gone, _ago(5)), _line("alive", _ago(1))],
    )
    _with_process_claim(
        ds,
        left.model_copy(
            update={"host": gone.host, "pid": gone.pid, "boot_id": gone.boot_id}
        ),
    )

    _restart_finishes(ds, written)


def test_a_restart_takes_the_process_claim_a_killed_commit_left_on_another_host_after_the_window(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    written = _written(ds)
    process = _on_another_host()
    left = _killed_commit(
        ds,
        monkeypatch,
        written,
        process,
        lines=[
            _started(process, _ago(WINDOW + 3600)),
            _line("alive", _ago(WINDOW + 30)),
        ],
    )
    _with_process_claim(
        ds,
        left.model_copy(
            update={
                "host": process.host,
                "pid": process.pid,
                "boot_id": process.boot_id,
            }
        ),
    )

    _restart_finishes(ds, written)


# --- a commit killed between its claim and its started ---------------------


def test_a_commit_killed_before_its_started_is_taken_once_its_marker_stops_changing(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch, clock: _Clock
) -> None:
    written = _written(ds)
    earlier = _on_another_host(1111)
    _ = _killed_commit(
        ds,
        monkeypatch,
        written,
        _on_another_host(),
        lines=[
            _started(earlier, _ago(7200)),
            _line("failed", _ago(7100)),
        ],
    )

    _restart_is_held(ds, written)
    clock.seconds += WINDOW - 1
    _restart_is_held(ds, written)
    clock.seconds += 2

    _restart_finishes(ds, written)


def test_a_commit_killed_before_its_started_with_no_commit_run_log_waits_for_its_expiry(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch, clock: _Clock
) -> None:
    written = _written(ds)
    _ = _killed_commit(ds, monkeypatch, written, _on_another_host())
    assert not (ds.base_dir / ".mosaic" / "runs" / f"{COMMIT}.jsonl").exists()

    _restart_is_held(ds, written)
    clock.seconds += 10 * WINDOW
    _restart_is_held(ds, written)


def test_a_commit_killed_before_its_started_with_no_run_log_is_taken_when_it_expires(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch, clock: _Clock
) -> None:
    written = _written(ds)
    _ = _killed_commit(
        ds, monkeypatch, written, _on_another_host(), expires_at=_ago(60)
    )
    clock.seconds += 10 * WINDOW

    _restart_finishes(ds, written)


# --- a second killed commit ------------------------------------------------


def test_a_second_killed_commit_of_the_batch_is_taken_after_the_first_was(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    written = _written(ds)
    first = _Process(HERE, exited_pid(), current_boot_id())
    _ = _killed_commit(
        ds,
        monkeypatch,
        written,
        first,
        lines=[_started(first, _ago(WINDOW + 7200)), _line("alive", _ago(7200))],
    )
    second = _on_another_host()
    _ = _killed_commit(
        ds,
        monkeypatch,
        written,
        second,
        lines=[
            _started(second, _ago(WINDOW + 3600)),
            _line("alive", _ago(WINDOW + 30)),
        ],
    )

    _restart_finishes(ds, written)


# --- release ---------------------------------------------------------------


def test_a_commit_whose_claim_was_taken_leaves_the_taker_s_claim(ds: Dataset) -> None:
    written = _written(ds)
    taker = _on_another_host(9)

    def taken(operation: str, path: Path) -> None:
        held = read_inflight(_marker_directory(ds))
        if held is not None and held.pid == os.getpid():
            write_inflight(
                _marker_directory(ds),
                held.model_copy(
                    update={
                        "host": taker.host,
                        "pid": taker.pid,
                        "boot_id": taker.boot_id,
                    }
                ),
            )

    ran = commit(ds, [written], hook=taken)

    assert ran.outcome.status == "finished"
    left = read_inflight(_marker_directory(ds))
    assert left is not None
    assert (left.host, left.pid) == (taker.host, taker.pid)

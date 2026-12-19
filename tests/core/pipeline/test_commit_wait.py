"""How long a commit waits for the records of an attempt that is over.

The commit's deadline for an attempt that wrote no terminal event of its own is the
earlier of two times: the visibility limit after its first look that read the attempt
ended or dead, and the limit plus one liveness interval after the commit first saw the
attempt's current last line while the attempt read alive. A process that this host
shows dead in the boot it began in needs no wait, because its writes are in this
host's page cache.

A commit placed late counts from the last line the writer itself wrote, when that
line names its process: the writer's last line plus the interval, the append lag, the
visibility limit and a margin of one interval, so a commit that finds an attempt long
dead is not held for a limit it no longer needs.

The commit runs on a stepped clock, and the wall clock that judges an attempt's
heartbeat runs ahead of the real one by the seconds the clock slept, so a wait of
a thousand seconds costs none.
"""

from __future__ import annotations

import socket
import subprocess
import sys
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Final

import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.commit import APPEND_VISIBILITY_SECONDS, RowsNotVisible
from mosaic.core.pipeline.index_commit import forget_pending, read_index_frame
from mosaic.core.pipeline.markers import current_boot_id
from mosaic.core.pipeline.rows_file import IndexMutation, RowsFileCorrupt
from mosaic.core.pipeline.visibility import VISIBILITY_LIMIT_VARIABLE
from mosaic.runlog import now_iso
from tests.helpers import (
    BATCH,
    INDEX_NAME,
    LONG_AGO,
    Ending,
    SteppedClock,
    WrittenAttempt,
    commit,
    execution_id,
    key_append,
    make_dataset,
    write_process,
    write_run_log,
    zero_fill_line,
)

pytestmark = pytest.mark.usefixtures("on_a_local_disk")

LIMIT: Final = 1000.0
"""A visibility limit longer than the liveness window of 600 s that the attempts declare."""

INTERVAL: Final = 60.0
"""The liveness interval that :func:`~tests.helpers.batch_attempts.started_line` declares."""


@pytest.fixture(autouse=True)
def a_limit_beyond_the_window(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, str(LIMIT))
    forget_pending()


@pytest.fixture
def ds(tmp_path: Path) -> Dataset:
    return make_dataset(tmp_path)


def keys_of(ds: Dataset) -> list[str]:
    return [str(key) for key in read_index_frame(ds.base_dir / INDEX_NAME)["key"]]


def a_killed_attempt(
    ds: Dataset,
    number: int,
    *keys: str,
    at: str = LONG_AGO,
    started: Mapping[str, object] | None = None,
    ending: Ending = "killed",
) -> WrittenAttempt:
    """Write attempt *number*, which wrote its rows and, by default, was killed.

    *started* overrides fields of its ``started`` line, which names a process of
    another host unless it says otherwise.
    """
    name = execution_id(number)
    mutations: list[IndexMutation] = [
        key_append(INDEX_NAME, key, run_id=f"r-{key}") for key in keys
    ]
    process = write_process(
        ds.base_dir, BATCH, name, f"P{name[-6:]}", mutations, ending=ending, at=at
    )
    first = {**process.lines[0], **(started or {})}
    _ = write_run_log(ds.base_dir, name, [first, *process.lines[1:]])
    return WrittenAttempt(execution_id=name, process=process)


def seconds_after_start(clock: SteppedClock) -> str:
    """The instant that the commit's wall clock reads when *clock* stands where it is."""
    return (datetime.now(UTC) + timedelta(seconds=clock.now)).isoformat()


def a_dead_pid() -> int:
    """The pid of a process that ran and ended."""
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    _ = child.wait()
    return child.pid


def this_host_and_boot(pid: int) -> dict[str, object]:
    """The fields of a ``started`` line that name a process of this host and boot."""
    return {"host": socket.gethostname(), "pid": pid, "boot_id": current_boot_id()}


def an_earlier_boot() -> str:
    """A boot name of the kind this host records, which proves a reboot since."""
    kind, _, value = current_boot_id().partition(":")
    if kind == "boot":
        return f"boot:{int(value) - 100_000}"
    if kind == "linux":
        return "linux:00000000-0000-0000-0000-000000000000"
    pytest.skip("this host names no boot")


# --- A commit that watched the attempt while it lived -------------------------------


def test_an_attempt_the_commit_saw_alive_is_taken_a_limit_and_an_interval_after_that(
    ds: Dataset,
) -> None:
    written = a_killed_attempt(ds, 1, "a", "b", at=now_iso())

    ran = commit(ds, [written])

    assert ran.outcome.status == "finished"
    assert keys_of(ds) == ["a", "b"]
    assert ran.link_times == [LIMIT + INTERVAL]


def test_a_line_that_appears_later_restarts_the_count(ds: Dataset) -> None:
    written = a_killed_attempt(ds, 1, "a", at=now_iso())
    clock = SteppedClock()
    appended: list[float] = []

    def write_a_line(operation: str, path: Path) -> None:
        if clock.now >= 50.0 and not appended:
            appended.append(clock.now)
            _ = write_run_log(
                ds.base_dir,
                written.execution_id,
                [{"t": seconds_after_start(clock), "ev": "alive"}],
            )

    ran = commit(ds, [written], hook=write_a_line, clock=clock)

    assert ran.outcome.status == "finished"
    assert ran.link_times == [appended[0] + LIMIT + INTERVAL]


def test_a_line_the_commit_did_not_see_alive_leaves_the_wait_at_the_limit_after_its_end(
    ds: Dataset,
) -> None:
    written = a_killed_attempt(ds, 1, "a", at=now_iso())
    clock = SteppedClock()
    appended: list[float] = []

    def end_the_attempt(operation: str, path: Path) -> None:
        if clock.now >= 100.0 and not appended:
            appended.append(clock.now)
            _ = write_run_log(
                ds.base_dir,
                written.execution_id,
                [{"t": seconds_after_start(clock), "ev": "failed", "error": "killed"}],
            )

    ran = commit(ds, [written], hook=end_the_attempt, clock=clock)

    assert ran.outcome.status == "finished"
    assert ran.link_times == [appended[0] + LIMIT]


# --- A commit that first sees the attempt over --------------------------------------


def test_an_attempt_that_is_dead_at_first_sight_is_taken_a_limit_after_it(
    ds: Dataset,
) -> None:
    written = a_killed_attempt(ds, 1, "a", "b")

    ran = commit(ds, [written])

    assert ran.outcome.status == "finished"
    assert keys_of(ds) == ["a", "b"]
    assert ran.link_times == [LIMIT]


def test_a_rows_file_short_of_its_acknowledged_count_gives_its_records_to_the_gap(
    ds: Dataset,
) -> None:
    written = a_killed_attempt(ds, 1, "a", "b", "c")
    zero_fill_line(written.path, '"seq":3,')

    ran = commit(ds, [written])

    assert ran.outcome.status == "finished"
    assert keys_of(ds) == ["a", "b"]
    assert ran.link_times == [LIMIT]


# --- A process that this host shows dead --------------------------------------------


def test_a_dead_pid_of_this_host_and_boot_is_taken_at_once(ds: Dataset) -> None:
    written = a_killed_attempt(
        ds, 1, "a", "b", started=this_host_and_boot(a_dead_pid())
    )

    ran = commit(ds, [written])

    assert ran.outcome.status == "finished"
    assert keys_of(ds) == ["a", "b"]
    assert ran.clock.sleeps == []
    assert ran.link_times == [0.0]


def test_a_dead_pid_of_an_earlier_boot_is_not_taken_at_once(ds: Dataset) -> None:
    started = {**this_host_and_boot(a_dead_pid()), "boot_id": an_earlier_boot()}
    written = a_killed_attempt(ds, 1, "a", "b", started=started)

    ran = commit(ds, [written])

    assert ran.outcome.status == "finished"
    assert keys_of(ds) == ["a", "b"]
    assert ran.link_times == [LIMIT]


def test_an_attempt_that_wrote_its_own_end_is_taken_without_a_wait(
    ds: Dataset,
) -> None:
    name = execution_id(1)
    process = write_process(
        ds.base_dir,
        BATCH,
        name,
        "Pown",
        [key_append(INDEX_NAME, "a", run_id="r-a")],
        ending="own",
        at=now_iso(),
    )
    _ = write_run_log(ds.base_dir, name, process.lines)

    ran = commit(ds, [name])

    assert keys_of(ds) == ["a"]
    assert ran.clock.sleeps == []
    assert ran.link_times == [0.0]


def test_a_dead_process_of_this_host_that_lacks_a_reported_record_is_corrupt_at_once(
    ds: Dataset,
) -> None:
    written = a_killed_attempt(
        ds,
        1,
        "a",
        "b",
        "c",
        started=this_host_and_boot(a_dead_pid()),
        ending="own",
    )
    zero_fill_line(written.path, '"seq":2,')
    clock = SteppedClock()

    with pytest.raises(RowsFileCorrupt, match="dead on this host") as raised:
        _ = commit(ds, [written], clock=clock)

    assert "after the attempt ended" not in str(raised.value)
    assert clock.sleeps == []


# --- A commit placed late counts from the writer's own last line --------------------

WORKER: Final = {"host": "worker-host", "pid": 4242, "boot_id": "linux:worker-boot"}
"""The process that :func:`~tests.helpers.batch_attempts.started_line` names."""


BACKOFF: Final = 30.0
"""The longest pause between two of the commit's looks, which a deadline short of the
visibility limit waits out the end of."""


def is_taken_after(link_time: float, bound: float) -> bool:
    """Whether a generation linked at *link_time* is the first look after *bound*."""
    return bound - 5.0 <= link_time <= bound + BACKOFF


def seconds_from_now(seconds: float) -> str:
    return (datetime.now(UTC) + timedelta(seconds=seconds)).isoformat()


def writes_its_last_line(ds: Dataset, written: WrittenAttempt, at: str) -> None:
    """Append an ``alive`` line that names the attempt's process, written at *at*."""
    _ = write_run_log(
        ds.base_dir, written.execution_id, [{"t": at, "ev": "alive", **WORKER}]
    )


def test_a_late_placed_commit_ends_its_wait_a_bound_after_the_writers_last_line(
    ds: Dataset,
) -> None:
    last = seconds_from_now(-700.0)
    written = a_killed_attempt(ds, 1, "a", "b", at=last)
    writes_its_last_line(ds, written, last)

    ran = commit(ds, [written])

    assert ran.outcome.status == "finished"
    assert keys_of(ds) == ["a", "b"]
    bound = -700.0 + INTERVAL + APPEND_VISIBILITY_SECONDS + LIMIT + INTERVAL
    assert is_taken_after(ran.link_times[0], bound)


def test_the_append_lag_is_the_measured_maximum_rounded_up_to_a_second() -> None:
    assert APPEND_VISIBILITY_SECONDS == 32.0


def test_a_commit_that_saw_the_attempt_alive_keeps_the_earlier_sighting_rule(
    ds: Dataset,
) -> None:
    now = now_iso()
    written = a_killed_attempt(ds, 1, "a", at=now)
    writes_its_last_line(ds, written, now)

    ran = commit(ds, [written])

    assert ran.outcome.status == "finished"
    assert ran.link_times == [pytest.approx(LIMIT + INTERVAL, abs=5.0)]


def test_a_commit_that_watched_the_attempt_die_ends_at_the_same_bound(
    ds: Dataset,
) -> None:
    last = seconds_from_now(-550.0)
    written = a_killed_attempt(ds, 1, "a", at=last)
    writes_its_last_line(ds, written, last)

    ran = commit(ds, [written])

    bound = -550.0 + INTERVAL + APPEND_VISIBILITY_SECONDS + LIMIT + INTERVAL
    assert ran.outcome.status == "finished"
    assert is_taken_after(ran.link_times[0], bound)


def test_the_bound_does_not_extend_the_wait_for_an_attempt_that_still_runs(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    short = 10.0
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, str(short))
    recent = seconds_from_now(-10.0)
    written = a_killed_attempt(ds, 1, "a", at=recent)
    writes_its_last_line(ds, written, recent)
    clock = SteppedClock()

    ran = commit(ds, [written], clock=clock)

    assert ran.outcome.status == "failed"
    assert isinstance(ran.outcome.refusal, RowsNotVisible)
    assert clock.now == pytest.approx(short)
    assert ran.link_times == []


def test_a_short_limit_is_waited_out_from_the_look_that_reads_the_attempt_over(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    short = 10.0
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, str(short))
    recent = seconds_from_now(-10.0)
    written = a_killed_attempt(ds, 1, "a", at=recent)
    writes_its_last_line(ds, written, recent)
    clock = SteppedClock()
    ended: list[float] = []

    def end_the_attempt(operation: str, path: Path) -> None:
        if clock.now >= 5.0 and not ended:
            ended.append(clock.now)
            _ = write_run_log(
                ds.base_dir,
                written.execution_id,
                [{"t": seconds_after_start(clock), "ev": "failed", "error": "killed"}],
            )

    ran = commit(ds, [written], hook=end_the_attempt, clock=clock)

    assert ran.outcome.status == "finished"
    assert ended[0] + short <= ran.link_times[0] <= ended[0] + short + BACKOFF


def test_a_late_attempt_does_not_end_the_wait_for_another_that_is_still_running(
    ds: Dataset,
) -> None:
    long_dead = seconds_from_now(-700.0)
    first = a_killed_attempt(ds, 1, "a", at=long_dead)
    writes_its_last_line(ds, first, long_dead)
    recent = seconds_from_now(-10.0)
    second = a_killed_attempt(ds, 2, "b", at=recent)
    writes_its_last_line(ds, second, recent)
    clock = SteppedClock()
    ended: list[float] = []

    def end_the_second(operation: str, path: Path) -> None:
        if clock.now >= 300.0 and not ended:
            ended.append(clock.now)
            _ = write_run_log(
                ds.base_dir,
                second.execution_id,
                [{"t": seconds_after_start(clock), "ev": "failed", "error": "killed"}],
            )

    ran = commit(ds, [first, second], hook=end_the_second, clock=clock)

    assert ran.outcome.status == "finished"
    assert keys_of(ds) == ["a", "b"]
    assert ended[0] + LIMIT <= ran.link_times[-1] <= ended[0] + LIMIT + 2 * INTERVAL


def test_an_attempt_whose_lines_name_no_process_waits_the_limit_after_its_end(
    ds: Dataset,
) -> None:
    written = a_killed_attempt(ds, 1, "a", at=seconds_from_now(-700.0))

    ran = commit(ds, [written])

    assert keys_of(ds) == ["a"]
    assert ran.link_times == [LIMIT]

"""How long a commit waits for the records of an attempt that is over.

The commit's deadline for an attempt that wrote no terminal event of its own is the
earlier of two times: the visibility limit after its first look that read the attempt
ended or dead, and the limit plus one liveness interval after the commit first saw the
attempt's current last line while the attempt read alive. A process that this host
shows dead in the boot it began in needs no wait, because its writes are in this
host's page cache.

A commit placed late counts from the last line the writer itself wrote, when that
line names its process: the writer's last line plus the interval, the append lag, the
visibility limit and a margin of one interval. A commit that finds an attempt long
dead is not held for a limit it no longer needs.

The commit runs on a stepped clock, and the wall clock that judges an attempt's
heartbeat runs ahead of the real one by the seconds the clock slept. A wait of
a thousand seconds costs none.
"""

from __future__ import annotations

import socket
import subprocess
import sys
from collections.abc import Callable, Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Final

import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.commit import APPEND_VISIBILITY_SECONDS, RowsNotVisible
from mosaic.core.pipeline.index_commit import forget_pending, read_index_frame
from mosaic.core.pipeline.markers import current_boot_id
from mosaic.core.pipeline.rows_file import IndexMutation, RowsFileCorrupt
from mosaic.core.pipeline.visibility import (
    DIRECTORY_CHANGE_AFTER_SECONDS,
    DIRECTORY_CHANGE_SETTLES_SECONDS,
    OS_VIEW,
    VISIBILITY_LIMIT_VARIABLE,
)
from mosaic.runlog import DroppedEntry, now_iso, run_log_path
from tests.helpers import (
    BATCH,
    INDEX_NAME,
    ENTRY_INDEX,
    LONG_AGO,
    Ending,
    Ran,
    RecordingView,
    SimulatedShare,
    SteppedClock,
    WrittenAttempt,
    commit,
    entry_append,
    entry_end_line,
    entry_start_line,
    execution_id,
    expect_entries,
    expected_record_path,
    key_append,
    make_dataset,
    shown_after_change,
    written_unseen,
    write_attempt,
    write_process,
    write_run_log,
    zero_fill_line,
)


LIMIT: Final = 1000.0
"""A visibility limit longer than the 600 s liveness window the attempts declare."""

INTERVAL: Final = 60.0
"""The liveness interval of :func:`~tests.helpers.batch_attempts.started_line`."""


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
    """The instant that the commit's wall clock reads when *clock* stands as it does."""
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


# --- A mount that hides a file until its directory changes ----------------------------


def a_hiding_mount(ds: Dataset) -> tuple[SimulatedShare, RecordingView]:
    """A share of the dataset, and the committing host's view of it, which misses
    another host's newest file until its directory changes."""
    share = SimulatedShare(ds.base_dir)
    host = share.host("committer")
    host.faults.hidden_until_changed = True
    return share, RecordingView(host)


@pytest.mark.parametrize(
    ("ending", "linked_at"),
    [("own", 0.0), ("killed", DIRECTORY_CHANGE_SETTLES_SECONDS)],
)
def test_a_commit_placed_late_takes_the_rows_of_a_hidden_file(
    ds: Dataset, ending: Ending, linked_at: float
) -> None:
    """A reported count is complete as soon as the file is visible. Without one,
    the commit waits for the change to settle."""
    written = a_killed_attempt(ds, 1, "a", "b", ending=ending)
    writes_its_last_line(ds, written, LONG_AGO)
    share, view = a_hiding_mount(ds)
    written_unseen(share, written.path)

    ran = commit(ds, [written], view=view)

    assert ran.outcome.status == "finished"
    assert keys_of(ds) == ["a", "b"]
    assert ran.link_times == [linked_at]


def test_a_commit_finds_the_run_log_that_the_mount_hides(ds: Dataset) -> None:
    written = a_killed_attempt(ds, 1, "a", at=now_iso(), ending="own")
    share, view = a_hiding_mount(ds)
    written_unseen(share, run_log_path(ds.base_dir, written.execution_id))

    ran = commit(ds, [written], view=view)

    assert ran.outcome.status == "finished"
    assert keys_of(ds) == ["a"]


def test_a_run_log_hidden_after_the_commit_started_is_found_by_a_later_change(
    ds: Dataset,
) -> None:
    written = a_killed_attempt(ds, 1, "a", at=now_iso(), ending="own")
    log = run_log_path(ds.base_dir, written.execution_id)
    text = log.read_bytes()
    log.unlink()
    share, view = a_hiding_mount(ds)
    clock = SteppedClock()
    appeared: list[float] = []

    def appear(operation: str, path: Path) -> None:
        if clock.now >= 10.0 and not appeared:
            appeared.append(clock.now)
            share.host("worker").write_bytes(log, text)

    ran = commit(ds, [written], view=view, hook=appear, clock=clock)

    assert ran.outcome.status == "finished"
    assert keys_of(ds) == ["a"]
    assert DIRECTORY_CHANGE_AFTER_SECONDS <= clock.now < LIMIT


def test_a_finished_commit_placed_again_finds_a_hidden_run_log(ds: Dataset) -> None:
    written = a_killed_attempt(ds, 1, "a", at=now_iso(), ending="own")
    assert commit(ds, [written]).outcome.status == "finished"
    share, view = a_hiding_mount(ds)
    written_unseen(share, run_log_path(ds.base_dir, written.execution_id))

    ran = commit(ds, [written], view=view)

    assert ran.outcome.status == "finished"
    assert ran.clock.now < LIMIT


@pytest.mark.parametrize(
    ("limit", "earliest", "latest"), [(LIMIT, 15.0, 15.0), (10.0, 2.5, 5.0)]
)
@pytest.mark.parametrize("ending", ["own", "killed"])
def test_a_rows_file_that_is_really_missing_ends_the_wait_once_a_change_has_settled(
    ds: Dataset,
    monkeypatch: pytest.MonkeyPatch,
    ending: Ending,
    limit: float,
    earliest: float,
    latest: float,
) -> None:
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, str(limit))
    written = a_killed_attempt(ds, 1, "a", ending=ending)
    writes_its_last_line(ds, written, LONG_AGO)
    written.path.unlink()
    clock = SteppedClock()

    if ending == "own":
        with pytest.raises(RowsFileCorrupt):
            _ = commit(ds, [written], clock=clock)
    else:
        assert commit(ds, [written], clock=clock).outcome.status == "finished"
        assert not (ds.base_dir / INDEX_NAME).exists()

    assert earliest <= clock.now <= latest


def test_a_limit_of_zero_changes_no_directory_and_holds_nothing(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, "0")
    written = a_killed_attempt(ds, 1, "a")
    writes_its_last_line(ds, written, LONG_AGO)
    view = RecordingView(OS_VIEW)

    ran = commit(ds, [written], view=view)

    assert ran.outcome.status == "finished"
    assert ran.clock.sleeps == []
    assert view.count("change_directory") == 0


def an_attempt_that_ends_late_in_the_wait(
    ds: Dataset,
    monkeypatch: pytest.MonkeyPatch,
    clock: SteppedClock,
    view: RecordingView,
) -> tuple[WrittenAttempt, Callable[[str, Path], None]]:
    """A killed attempt that the commit reads alive until 7 s, under a limit of 100 s,
    whose rows file is shown 10 s after the change that the wait makes at 100 s.

    The deadline of the attempt is 107 s, 7 s after that change.
    """
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, "100")
    written = a_killed_attempt(ds, 1, "a", at=now_iso())
    log = run_log_path(ds.base_dir, written.execution_id)
    shown = shown_after_change(view, clock, written.path, after=10.0, since=90.0)
    ended: list[float] = []

    def hook(operation: str, path: Path) -> None:
        shown(operation, path)
        if clock.now >= 5.0 and not ended and path != log:
            ended.append(clock.now)
            _ = write_run_log(
                ds.base_dir,
                written.execution_id,
                [{"t": seconds_after_start(clock), "ev": "failed", "error": "killed"}],
            )

    return written, hook


def test_a_deadline_that_passes_just_after_a_change_waits_for_the_change_to_settle(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = SteppedClock()
    view = RecordingView(OS_VIEW)
    written, hook = an_attempt_that_ends_late_in_the_wait(ds, monkeypatch, clock, view)

    ran = commit(ds, [written], view=view, hook=hook, clock=clock)

    assert ran.outcome.status == "finished"
    assert keys_of(ds) == ["a"]
    assert ran.link_times == [100.0 + DIRECTORY_CHANGE_SETTLES_SECONDS]


def test_a_look_that_runs_past_the_settle_time_does_not_end_the_wait(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = SteppedClock()
    view = RecordingView(OS_VIEW)
    written, hook = an_attempt_that_ends_late_in_the_wait(ds, monkeypatch, clock, view)
    slowed: list[float] = []

    def slow(operation: str, path: Path) -> None:
        hook(operation, path)
        if (
            operation == "read_bytes"
            and path == written.path
            and clock.now >= 105.0
            and not slowed
        ):
            slowed.append(clock.now)
            clock.now += 10.0

    ran = commit(ds, [written], view=view, hook=slow, clock=clock)

    assert slowed
    assert ran.outcome.status == "finished"
    assert keys_of(ds) == ["a"]


# --- Looks that take longer than the interval between two changes ---------------------


SLOW_LOOK: Final = DIRECTORY_CHANGE_AFTER_SECONDS + 10.0
"""A look longer than the interval, so that the wait changes after every look."""


def slow_looks(
    ds: Dataset, written: WrittenAttempt, clock: SteppedClock
) -> Callable[[str, Path], None]:
    """Make each read of the run-log of *written*, one a look, take ``SLOW_LOOK``.

    A commit that is still waiting after ten limits fails the test.
    """
    log = run_log_path(ds.base_dir, written.execution_id)

    def hook(operation: str, path: Path) -> None:
        if operation == "read_bytes" and path == log:
            assert clock.now < 10 * LIMIT, "the commit does not end"
            clock.now += SLOW_LOOK

    return hook


@pytest.mark.parametrize("at", ["long ago", "now"])
@pytest.mark.parametrize("ending", ["own", "killed"])
def test_slow_looks_still_end_the_wait_for_a_missing_rows_file(
    ds: Dataset, ending: Ending, at: str
) -> None:
    """An attempt of long ago is past its deadline at the first look. The deadline of
    one of now passes while the commit waits."""
    written = a_killed_attempt(
        ds, 1, "a", at=LONG_AGO if at == "long ago" else now_iso(), ending=ending
    )
    if at == "long ago":
        writes_its_last_line(ds, written, LONG_AGO)
    written.path.unlink()
    clock = SteppedClock()
    hook = slow_looks(ds, written, clock)

    if ending == "own":
        with pytest.raises(RowsFileCorrupt):
            _ = commit(ds, [written], hook=hook, clock=clock)
    else:
        ran = commit(ds, [written], hook=hook, clock=clock)
        assert ran.outcome.status == "finished"
        assert not (ds.base_dir / INDEX_NAME).exists()


def test_slow_looks_take_the_rows_of_a_file_that_the_change_shows(
    ds: Dataset,
) -> None:
    written = a_killed_attempt(ds, 1, "a", "b")
    writes_its_last_line(ds, written, LONG_AGO)
    share, view = a_hiding_mount(ds)
    written_unseen(share, written.path)
    clock = SteppedClock()

    ran = commit(
        ds, [written], view=view, hook=slow_looks(ds, written, clock), clock=clock
    )

    assert ran.outcome.status == "finished"
    assert keys_of(ds) == ["a", "b"]


def test_a_deadline_that_moves_later_drops_the_hold_of_the_earlier_one(
    ds: Dataset,
) -> None:
    """The attempt is held at the first look. A line that then appears moves the
    deadline to 121 s, a second after the wait's change at 120 s, so the attempt
    is held again for that change to settle."""
    written = a_killed_attempt(ds, 1, "a")
    writes_its_last_line(ds, written, LONG_AGO)
    later = seconds_from_now(121.0 - (LIMIT + 2 * INTERVAL + APPEND_VISIBILITY_SECONDS))
    clock = SteppedClock()
    appended: list[float] = []

    def write_a_line(operation: str, path: Path) -> None:
        if clock.now >= 1.0 and not appended:
            appended.append(clock.now)
            writes_its_last_line(ds, written, later)

    ran = commit(ds, [written], hook=write_a_line, clock=clock)

    assert appended[0] < DIRECTORY_CHANGE_SETTLES_SECONDS
    assert ran.outcome.status == "finished"
    assert keys_of(ds) == ["a"]
    assert ran.link_times == [
        DIRECTORY_CHANGE_AFTER_SECONDS + DIRECTORY_CHANGE_SETTLES_SECONDS
    ]


# --- A batch of one, whose record the mount may hide ----------------------------------


S1: Final = ("g", "s1")
S2: Final = ("g", "s2")


def a_batch_of_one(ds: Dataset, *, ending: Ending) -> WrittenAttempt:
    """Write the one attempt of the batch named for it, which rows ``S1`` alone."""
    name = execution_id(1)
    key = "__".join(S1)
    return write_attempt(
        ds.base_dir,
        name,
        name,
        [entry_append([S1])],
        ending=ending,
        run_id="r",
        extra_lines=[entry_start_line(key), entry_end_line(key, rowed=True)],
    )


def commit_of_one(
    ds: Dataset,
    written: WrittenAttempt,
    clock: SteppedClock,
    view: RecordingView,
    hook: Callable[[str, Path], None],
) -> Ran:
    return commit(
        ds,
        [written],
        batch=written.execution_id,
        view=view,
        hook=hook,
        clock=clock,
    )


def test_a_batch_of_one_waits_for_its_hidden_record_and_lists_an_unreached_entry(
    ds: Dataset,
) -> None:
    written = a_batch_of_one(ds, ending="killed")
    _ = expect_entries(ds, [S1, S2], batch=written.execution_id)
    clock = SteppedClock()
    view = RecordingView(OS_VIEW)
    record = expected_record_path(ds.base_dir, written.execution_id)
    shown = shown_after_change(view, clock, record, after=5.0)

    ran = commit_of_one(ds, written, clock, view, shown)

    assert ran.outcome.entries_dropped == (
        DroppedEntry(ENTRY_INDEX, "r", S2, "not_reached"),
    )


def test_a_slow_look_for_a_hidden_record_is_followed_by_another(
    ds: Dataset, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A first look that runs past the limit still leaves one after the change has
    settled."""
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, "10")
    written = a_batch_of_one(ds, ending="own")
    _ = expect_entries(ds, [S1, S2], batch=written.execution_id)
    clock = SteppedClock()
    view = RecordingView(OS_VIEW)
    record = expected_record_path(ds.base_dir, written.execution_id)
    shown = shown_after_change(view, clock, record, after=5.0)
    slowed: list[float] = []

    def slow(operation: str, path: Path) -> None:
        shown(operation, path)
        if operation == "read_bytes" and path == record and not slowed:
            slowed.append(clock.now)
            clock.now += 20.0

    ran = commit_of_one(ds, written, clock, view, slow)

    assert slowed
    assert [item.entry for item in ran.outcome.entries_dropped] == [S2]


@pytest.mark.parametrize(
    ("limit", "earliest", "latest"), [(LIMIT, 15.0, 15.0), (10.0, 2.5, 5.0)]
)
def test_a_batch_of_one_with_no_record_finishes_once_the_change_has_settled(
    ds: Dataset,
    monkeypatch: pytest.MonkeyPatch,
    limit: float,
    earliest: float,
    latest: float,
) -> None:
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, str(limit))
    written = a_batch_of_one(ds, ending="own")

    ran = commit(ds, [written], batch=written.execution_id)

    assert ran.outcome.status == "finished"
    assert ran.outcome.entries_dropped == ()
    assert earliest <= ran.clock.now <= latest


def test_a_record_of_a_batch_of_one_that_is_visible_is_not_waited_for(
    ds: Dataset,
) -> None:
    written = a_batch_of_one(ds, ending="own")
    _ = expect_entries(ds, [S1], batch=written.execution_id)

    ran = commit(ds, [written], batch=written.execution_id)

    assert ran.outcome.status == "finished"
    assert ran.clock.sleeps == []

"""A claim's holder is judged by its process and its run-log, not by its expiry alone.

``process_liveness.inflight_state`` reads a marker's host, pid, boot and claim
time against the run-log of the execution the marker names. A holder on this
host and boot is live while its process runs. A holder on another host that
matches the last ``started`` of its run-log is judged by that run-log's
silence, one that matches an earlier ``started`` is dead, and one that matches
none is judged by whether its marker has changed. One whose execution has no
run-log is judged by its expiry. Every caller takes a ``dead`` holder's claim
over through a token, and sweep deletes another host's dead claim only once the
holder's last line is older than the liveness window plus the visibility limit.

The run-logs are written as lines, with the times a test chooses, so the window
boundaries are exact.
"""

from __future__ import annotations

import datetime
import os
import socket
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path

import pytest

import mosaic.core.pipeline.entry_claim as entry_claim
from mosaic.core.dataset import Dataset
from mosaic.core.pipeline import process_liveness
from mosaic.core.pipeline.entry_claim import (
    RunRootHeld,
    claim_run_root,
    discard_if_empty,
    empty_claimed_run_root,
    release_entry,
    take_entry,
)
from mosaic.core.pipeline.job import JobContext, job_context
from mosaic.core.pipeline.markers import (
    INFLIGHT_MARKER_NAME,
    InflightMarker,
    InflightState,
    current_boot_id,
    is_claim_file,
    read_inflight,
    write_inflight,
)
from mosaic.core.pipeline.process_liveness import inflight_state
from mosaic.core.pipeline.sweep import classify_entry
from mosaic.core.pipeline.visibility import visibility_limit
from mosaic.runlog import LIVENESS_STALE_INTERVALS
from mosaic.tracking.trex.conversion_cache import claim_slot
from tests.helpers import (
    UNREAD_CLAIM,
    exited_pid,
    failing_claim_reads,
    in_pid_namespace,
    live_taker_of,
    make_dataset,
    remove_as_it_is_found,
    taker_of,
    unwaited_claim_reads,
    write_run_log,
)

UTC = datetime.UTC
HERE = socket.gethostname()
BOOT = current_boot_id()
ELSEWHERE = "node-elsewhere"
ELSEWHERE_BOOT = "linux:elsewhere-boot"
NOW = datetime.datetime(2026, 12, 18, 12, 0, tzinfo=UTC)
INTERVAL = 60.0
WINDOW = LIVENESS_STALE_INTERVALS * INTERVAL
LIMIT = 1800.0
TOKEN_GLOB = ".mosaic-inflight.taken-*"


def _at(seconds_before_now: float, *, now: datetime.datetime = NOW) -> str:
    return (now - datetime.timedelta(seconds=seconds_before_now)).isoformat()


def _earlier_boot() -> str:
    """A boot name of this host's kind that is not this host's current boot."""
    kind, _, value = BOOT.partition(":")
    if kind == "boot":
        return f"boot:{int(value) - 100_000}"
    return "linux:an-earlier-boot"


def _marker(
    execution_id: str = "HOLDER",
    *,
    host: str = ELSEWHERE,
    pid: int = 4242,
    boot_id: str = ELSEWHERE_BOOT,
    started_at: str | None = None,
    expires_in: float = 3600.0,
    now: datetime.datetime = NOW,
) -> InflightMarker:
    return InflightMarker(
        execution_id=execution_id,
        host=host,
        pid=pid,
        boot_id=boot_id,
        started_at=started_at or _at(3600, now=now),
        expires_at=(now + datetime.timedelta(seconds=expires_in)).isoformat(),
    )


def _started(
    at: str,
    *,
    host: str = ELSEWHERE,
    pid: int = 4242,
    boot_id: str = ELSEWHERE_BOOT,
    interval: float | None = INTERVAL,
) -> dict[str, object]:
    line: dict[str, object] = {
        "t": at,
        "ev": "started",
        "kind": "feature",
        "target": "speed",
        "owner": "",
        "host": host,
        "pid": pid,
        "created_at": at,
        "boot_id": boot_id,
    }
    if interval is not None:
        line["liveness_interval"] = interval
    return line


def _alive(at: str) -> dict[str, object]:
    return {"t": at, "ev": "alive"}


def _finished(at: str) -> dict[str, object]:
    return {"t": at, "ev": "finished"}


def _log(base: Path, execution_id: str, lines: Sequence[Mapping[str, object]]) -> None:
    _ = write_run_log(base, execution_id, lines)


def _state(
    tmp_path: Path,
    marker: InflightMarker | None,
    *,
    now: datetime.datetime = NOW,
    execution_id: str = "TAKER",
    extra_silence_seconds: float = 0.0,
) -> InflightState:
    return inflight_state(
        marker,
        work_dir=tmp_path / "claimed",
        run_log_base=tmp_path,
        execution_id=execution_id,
        now=now,
        extra_silence_seconds=extra_silence_seconds,
    )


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


# --- A holder on this host --------------------------------------------------


def test_a_marker_naming_this_process_is_mine(tmp_path: Path) -> None:
    marker = _marker("TAKER", host=HERE, pid=os.getpid(), boot_id=BOOT)

    assert _state(tmp_path, marker) == "mine"


def test_a_marker_of_this_execution_left_by_another_process_is_judged_as_a_holder(
    tmp_path: Path,
) -> None:
    gone = _marker("TAKER", host=HERE, pid=exited_pid(), boot_id=BOOT)

    assert _state(tmp_path, gone) == "dead"


def test_a_holder_on_this_host_whose_process_is_gone_reads_dead_at_once(
    tmp_path: Path,
) -> None:
    gone = _marker(host=HERE, pid=exited_pid(), boot_id=BOOT, expires_in=7200)

    assert _state(tmp_path, gone) == "dead"


def test_a_holder_of_an_earlier_boot_on_this_host_reads_dead(tmp_path: Path) -> None:
    stale = _marker(host=HERE, pid=os.getpid(), boot_id=_earlier_boot())

    assert _state(tmp_path, stale) == "dead"


def test_a_holder_whose_process_runs_here_is_live_whatever_its_expiry(
    tmp_path: Path,
) -> None:
    running = _marker(
        host=HERE,
        pid=os.getpid(),
        boot_id=BOOT,
        started_at=datetime.datetime.now(UTC).isoformat(),
        expires_in=-7200,
    )

    assert _state(tmp_path, running) == "live"


def test_a_finished_run_log_frees_a_claim_whose_process_still_runs(
    tmp_path: Path,
) -> None:
    """A long-lived process leaves the claim of a one-shot op behind when it ends."""
    started = datetime.datetime.now(UTC).isoformat()
    _log(
        tmp_path,
        "HOLDER",
        [
            _started(started, host=HERE, pid=os.getpid(), boot_id=BOOT),
            _finished(started),
        ],
    )
    claim = _marker(
        host=HERE, pid=os.getpid(), boot_id=BOOT, started_at=started, expires_in=7200
    )

    assert _state(tmp_path, claim) == "orphaned"


# --- A holder in another pid namespace of this host -------------------------

HERE_NAMESPACE = "pid:[4026531836]"
OTHER_NAMESPACE = "pid:[4026532999]"


def _in_namespace(monkeypatch: pytest.MonkeyPatch) -> None:
    in_pid_namespace(monkeypatch, HERE_NAMESPACE)


def test_a_marker_of_this_process_with_its_namespace_recorded_is_mine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _in_namespace(monkeypatch)
    marker = _marker("TAKER", host=HERE, pid=os.getpid(), boot_id=BOOT).model_copy(
        update={"pid_ns": HERE_NAMESPACE}
    )

    assert _state(tmp_path, marker) == "mine"


def test_a_marker_of_another_namespace_with_this_pid_and_boot_is_not_mine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two containers on one host and boot, each running mosaic as the same pid."""
    _in_namespace(monkeypatch)
    other = _marker("TAKER", host=HERE, pid=os.getpid(), boot_id=BOOT).model_copy(
        update={"pid_ns": OTHER_NAMESPACE}
    )

    assert _state(tmp_path, other) != "mine"


def test_a_pid_check_of_a_booted_marker_stays_within_its_namespace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A pid that is gone here says nothing of the process in another namespace."""
    _in_namespace(monkeypatch)
    gone = _marker(host=HERE, pid=exited_pid(), boot_id=BOOT, expires_in=7200)

    assert (
        _state(tmp_path, gone.model_copy(update={"pid_ns": HERE_NAMESPACE})) == "dead"
    )
    assert (
        _state(tmp_path, gone.model_copy(update={"pid_ns": OTHER_NAMESPACE})) == "live"
    )
    assert _state(tmp_path, gone) == "dead"


def test_a_pid_check_of_a_marker_without_a_boot_stays_within_its_namespace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _in_namespace(monkeypatch)
    gone = _marker(host=HERE, pid=exited_pid(), boot_id="", expires_in=7200)

    assert (
        _state(tmp_path, gone.model_copy(update={"pid_ns": HERE_NAMESPACE})) == "dead"
    )
    assert (
        _state(tmp_path, gone.model_copy(update={"pid_ns": OTHER_NAMESPACE})) == "live"
    )
    assert _state(tmp_path, gone) == "dead"


def test_a_reader_that_cannot_name_its_namespace_checks_a_recorded_pid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    in_pid_namespace(monkeypatch, "")
    gone = _marker(host=HERE, pid=exited_pid(), boot_id=BOOT, expires_in=7200)

    assert (
        _state(tmp_path, gone.model_copy(update={"pid_ns": OTHER_NAMESPACE})) == "dead"
    )


def test_a_started_record_of_another_namespace_does_not_name_the_holder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The run-log of an id that two containers share names the last one's process."""
    _in_namespace(monkeypatch)
    started = {
        **_started(_at(900), host=HERE, pid=4242, boot_id=BOOT),
        "pid_ns": OTHER_NAMESPACE,
    }
    _log(tmp_path, "HOLDER", [started, _finished(_at(800))])
    holder = _marker(host=HERE, pid=4242, boot_id=BOOT).model_copy(
        update={"pid_ns": HERE_NAMESPACE}
    )

    assert _state(tmp_path, holder) != "orphaned"
    assert _state(tmp_path, holder.model_copy(update={"pid_ns": ""})) == "orphaned"


def test_a_started_record_without_a_namespace_names_a_holder_of_any(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _in_namespace(monkeypatch)
    started = _started(_at(900), host=HERE, pid=4242, boot_id=BOOT)
    _log(tmp_path, "HOLDER", [started, _finished(_at(800))])
    holder = _marker(host=HERE, pid=4242, boot_id=BOOT).model_copy(
        update={"pid_ns": OTHER_NAMESPACE}
    )

    assert _state(tmp_path, holder) == "orphaned"


def test_a_started_record_of_the_holders_namespace_names_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _in_namespace(monkeypatch)
    started = {
        **_started(_at(900), host=HERE, pid=4242, boot_id=BOOT),
        "pid_ns": HERE_NAMESPACE,
    }
    _log(tmp_path, "HOLDER", [started, _finished(_at(800))])
    holder = _marker(host=HERE, pid=4242, boot_id=BOOT).model_copy(
        update={"pid_ns": HERE_NAMESPACE}
    )

    assert _state(tmp_path, holder) == "orphaned"


@pytest.mark.parametrize(
    ("recorded", "reader", "local"),
    [
        (HERE_NAMESPACE, HERE_NAMESPACE, True),
        (OTHER_NAMESPACE, HERE_NAMESPACE, False),
        ("", HERE_NAMESPACE, True),
        (OTHER_NAMESPACE, "", True),
    ],
)
def test_a_pid_is_local_where_the_namespaces_agree(
    monkeypatch: pytest.MonkeyPatch, recorded: str, reader: str, local: bool
) -> None:
    in_pid_namespace(monkeypatch, reader)

    assert process_liveness.is_local(HERE, recorded) is local


# --- A holder on another host that matches its run-log ----------------------


def _holder_log(tmp_path: Path, *, silent_for: float) -> None:
    """A run-log of the holder whose last line is *silent_for* seconds old."""
    _log(
        tmp_path,
        "HOLDER",
        [_started(_at(silent_for + 300)), _alive(_at(silent_for))],
    )


def test_a_holder_on_another_host_is_taken_after_the_window_and_not_before(
    tmp_path: Path,
) -> None:
    claim = _marker()

    _holder_log(tmp_path, silent_for=WINDOW - 1)
    assert _state(tmp_path, claim) == "live"

    _holder_log(tmp_path, silent_for=WINDOW + 1)
    assert _state(tmp_path, claim) == "dead"


def test_an_alive_holder_past_its_expiry_stays_live(tmp_path: Path) -> None:
    _holder_log(tmp_path, silent_for=30)
    claim = _marker(expires_in=-7200)

    assert _state(tmp_path, claim) == "live"


def test_a_holder_that_ended_reads_orphaned(tmp_path: Path) -> None:
    _log(tmp_path, "HOLDER", [_started(_at(900)), _finished(_at(800))])

    assert _state(tmp_path, _marker()) == "orphaned"


def test_a_holder_that_declares_no_interval_falls_back_to_the_expiry(
    tmp_path: Path,
) -> None:
    _log(tmp_path, "HOLDER", [_started(_at(9000), interval=None)])

    assert _state(tmp_path, _marker(expires_in=600)) == "live"
    assert _state(tmp_path, _marker(expires_in=-600)) == "expired"


def test_a_marker_that_matches_an_earlier_started_reads_dead(tmp_path: Path) -> None:
    _log(
        tmp_path,
        "HOLDER",
        [
            _started(_at(900), pid=4242),
            _started(_at(60), pid=5151),
            _alive(_at(10)),
        ],
    )

    assert _state(tmp_path, _marker(pid=4242)) == "dead"
    assert _state(tmp_path, _marker(pid=5151)) == "live"


def test_a_marker_matches_by_host_pid_and_boot_together(tmp_path: Path) -> None:
    """A process of the same pid on another boot is another process."""
    _log(tmp_path, "HOLDER", [_started(_at(900)), _alive(_at(10))])

    reused = _marker(boot_id="linux:a-later-boot")

    assert _state(tmp_path, reused, execution_id="TAKER") != "orphaned"
    assert _state(tmp_path, _marker()) == "live"


def test_the_window_follows_the_interval_the_holder_declared(tmp_path: Path) -> None:
    _log(
        tmp_path,
        "HOLDER",
        [
            _started(_at(400), interval=5.0),
            _alive(_at(LIVENESS_STALE_INTERVALS * 5 + 1)),
        ],
    )

    assert _state(tmp_path, _marker()) == "dead"


def test_a_dead_holder_on_another_host_waits_for_the_extra_silence(
    tmp_path: Path,
) -> None:
    _holder_log(tmp_path, silent_for=WINDOW + 60)

    assert _state(tmp_path, _marker()) == "dead"
    assert _state(tmp_path, _marker(), extra_silence_seconds=LIMIT) == "live"

    _holder_log(tmp_path, silent_for=WINDOW + LIMIT + 60)
    assert _state(tmp_path, _marker(), extra_silence_seconds=LIMIT) == "dead"


def test_the_extra_silence_never_delays_a_dead_holder_on_this_host(
    tmp_path: Path,
) -> None:
    gone = _marker(host=HERE, pid=exited_pid(), boot_id=BOOT)

    assert _state(tmp_path, gone, extra_silence_seconds=LIMIT) == "dead"


def test_the_extra_silence_counts_an_earlier_process_from_the_next_started(
    tmp_path: Path,
) -> None:
    _log(
        tmp_path,
        "HOLDER",
        [_started(_at(9000), pid=4242), _started(_at(60), pid=5151)],
    )

    assert _state(tmp_path, _marker(pid=4242), extra_silence_seconds=LIMIT) == "live"

    _log(
        tmp_path,
        "OTHER",
        [_started(_at(9000), pid=4242), _started(_at(4000), pid=5151)],
    )
    assert (
        _state(
            tmp_path,
            _marker("OTHER", pid=4242),
            extra_silence_seconds=LIMIT,
        )
        == "dead"
    )


# --- A holder on another host that matches no started ------------------------


def test_a_marker_that_matches_no_started_is_taken_once_unchanged_for_the_window(
    tmp_path: Path, clock: _Clock
) -> None:
    _log(tmp_path, "HOLDER", [_started(_at(3000), pid=1111)])
    claim = _marker(pid=4242)

    assert _state(tmp_path, claim) == "live"
    clock.seconds += WINDOW - 1
    assert _state(tmp_path, claim) == "live"
    clock.seconds += 2
    assert _state(tmp_path, claim) == "dead"


def test_a_marker_whose_run_log_holds_no_started_is_taken_once_unchanged_for_the_window(
    tmp_path: Path, clock: _Clock
) -> None:
    _log(tmp_path, "HOLDER", [_alive(_at(30))])
    claim = _marker()

    assert _state(tmp_path, claim) == "live"
    clock.seconds += WINDOW + 1
    assert _state(tmp_path, claim) == "dead"


def test_a_holder_with_no_run_log_is_live_until_its_expiry_however_long_unchanged(
    tmp_path: Path, clock: _Clock
) -> None:
    claim = _marker(expires_in=600)

    assert _state(tmp_path, claim) == "live"
    clock.seconds += 10 * WINDOW
    assert _state(tmp_path, claim) == "live"
    assert _state(tmp_path, claim, extra_silence_seconds=LIMIT) == "live"


def test_a_holder_with_no_run_log_is_expired_after_its_expiry(
    tmp_path: Path, clock: _Clock
) -> None:
    claim = _marker(expires_in=600)

    assert _state(tmp_path, claim) == "live"
    clock.seconds += 10 * WINDOW
    later = NOW + datetime.timedelta(seconds=601)
    assert _state(tmp_path, claim, now=later) == "expired"


def test_a_holder_that_names_no_execution_has_no_run_log_and_falls_to_its_expiry(
    tmp_path: Path, clock: _Clock
) -> None:
    claim = _marker(execution_id="", expires_in=600)

    assert _state(tmp_path, claim) == "live"
    clock.seconds += 10 * WINDOW
    assert _state(tmp_path, claim) == "live"


def test_a_re_stamped_marker_that_matches_no_started_stays_live(
    tmp_path: Path, clock: _Clock
) -> None:
    _log(tmp_path, "HOLDER", [_started(_at(3000), pid=1111)])
    claim = _marker()
    assert _state(tmp_path, claim) == "live"

    for step in range(1, 5):
        clock.seconds += WINDOW - 1
        restamped = _marker(expires_in=3600 + step)
        assert _state(tmp_path, restamped) == "live"


def test_the_unchanged_window_is_counted_per_directory(
    tmp_path: Path, clock: _Clock
) -> None:
    _log(tmp_path, "HOLDER", [_started(_at(3000), pid=1111)])
    claim = _marker()
    assert (
        inflight_state(
            claim,
            work_dir=tmp_path / "first",
            run_log_base=tmp_path,
            execution_id="TAKER",
            now=NOW,
        )
        == "live"
    )
    clock.seconds += WINDOW + 1

    assert (
        inflight_state(
            claim,
            work_dir=tmp_path / "second",
            run_log_base=tmp_path,
            execution_id="TAKER",
            now=NOW,
        )
        == "live"
    )


def test_a_marker_that_matches_no_started_counts_the_extra_silence_too(
    tmp_path: Path, clock: _Clock
) -> None:
    _log(tmp_path, "HOLDER", [_started(_at(3000), pid=1111)])
    claim = _marker()
    assert _state(tmp_path, claim, extra_silence_seconds=LIMIT) == "live"

    clock.seconds += WINDOW + 1
    assert _state(tmp_path, claim, extra_silence_seconds=LIMIT) == "live"
    clock.seconds += LIMIT
    assert _state(tmp_path, claim, extra_silence_seconds=LIMIT) == "dead"


def test_a_marker_that_matches_no_started_still_lapses_by_its_expiry(
    tmp_path: Path, clock: _Clock
) -> None:
    _log(tmp_path, "HOLDER", [_started(_at(3000), pid=1111)])
    assert _state(tmp_path, _marker(expires_in=-60)) == "expired"


def test_a_marker_that_matches_no_started_on_this_host_is_judged_by_its_pid(
    tmp_path: Path,
) -> None:
    _log(tmp_path, "HOLDER", [_started(_at(3000), host=HERE, pid=1111, boot_id=BOOT)])
    gone = _marker(host=HERE, pid=exited_pid(), boot_id=BOOT)

    assert _state(tmp_path, gone) == "dead"


def test_a_holder_on_this_host_with_no_run_log_is_judged_by_its_pid(
    tmp_path: Path,
) -> None:
    gone = _marker(host=HERE, pid=exited_pid(), boot_id=BOOT, expires_in=3600)

    assert _state(tmp_path, gone) == "dead"


# --- A marker without a boot ------------------------------------------------


def test_a_marker_without_a_boot_on_this_host_is_judged_by_its_pid(
    tmp_path: Path,
) -> None:
    gone = _marker(host=HERE, pid=exited_pid(), boot_id="")

    assert _state(tmp_path, gone) == "dead"


def test_a_marker_without_a_boot_on_another_host_is_judged_by_its_expiry(
    tmp_path: Path, clock: _Clock
) -> None:
    claim = _marker(boot_id="", expires_in=600)

    assert _state(tmp_path, claim) == "live"
    clock.seconds += 10 * WINDOW
    assert _state(tmp_path, claim) == "live"
    assert _state(tmp_path, _marker(boot_id="", expires_in=-1)) == "expired"


def test_a_marker_without_a_boot_that_names_no_run_log_falls_to_its_expiry(
    tmp_path: Path,
) -> None:
    assert _state(tmp_path, _marker(boot_id="", expires_in=-1)) == "expired"
    assert _state(tmp_path, _marker(boot_id="", expires_in=60)) == "live"


# --- The callers take a dead holder's claim over ----------------------------


@pytest.fixture
def ds(tmp_path: Path) -> Dataset:
    return make_dataset(tmp_path / "ds")


@pytest.fixture
def ctx(ds: Dataset) -> Iterator[JobContext]:
    with job_context(ds, kind="feature", target="claims") as context:
        yield context


def _tokens(work_dir: Path) -> list[Path]:
    return sorted(work_dir.glob(TOKEN_GLOB))


def _planted(
    directory: Path, holder: InflightMarker, *, files: Sequence[str] = ()
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    write_inflight(directory, holder)
    for name in files:
        _ = (directory / name).write_text("work\n")
    return directory


def _held_by_a_dead_process() -> InflightMarker:
    return _marker("DEAD", host=HERE, pid=exited_pid(), boot_id=BOOT)


def _wall_marker(*, silent_for: float, ds: Dataset) -> InflightMarker:
    """A holder on another host whose run-log's last line is *silent_for* old."""
    now = datetime.datetime.now(UTC)
    _log(
        ds.base_dir,
        "REMOTE",
        [
            _started(_at(silent_for + 300, now=now)),
            _alive(_at(silent_for, now=now)),
        ],
    )
    return _marker("REMOTE", now=now)


def test_take_entry_takes_over_a_dead_holder_on_this_host_at_once(
    ds: Dataset, ctx: JobContext, tmp_path: Path
) -> None:
    run_root = tmp_path / "root"
    _ = _planted(run_root / "seq", _held_by_a_dead_process())

    taken = take_entry(ds, ctx, run_root, "seq", overwrite=False)

    assert taken is not None
    work_dir, marker = taken
    held = read_inflight(work_dir)
    assert held is not None and held.execution_id == ctx.execution_id
    assert marker.execution_id == ctx.execution_id
    assert len(_tokens(work_dir)) == 1


def test_take_entry_creates_the_claim_again_when_its_holder_let_go_meanwhile(
    ds: Dataset, ctx: JobContext, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_root = tmp_path / "root"
    work_dir = _planted(run_root / "seq", _held_by_a_dead_process())
    reads: list[Path] = []
    real_read = entry_claim.read_inflight

    def read_after_the_holder_released(
        directory: Path, *, claim_name: str = INFLIGHT_MARKER_NAME
    ) -> InflightMarker | None:
        if reads:
            return real_read(directory, claim_name=claim_name)
        reads.append(directory)
        (directory / INFLIGHT_MARKER_NAME).unlink()
        return None

    monkeypatch.setattr(entry_claim, "read_inflight", read_after_the_holder_released)

    taken = take_entry(ds, ctx, run_root, "seq", overwrite=False)

    assert taken is not None
    assert _tokens(work_dir) == []


def _holder_that_ends_while_it_is_judged(
    ds: Dataset,
    work_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    after_the_end: Callable[[], None] = lambda: None,
) -> None:
    """Plant a live claim whose holder releases it and ends after its first read.

    The reader has read the claim by then and has yet to read the run-log, so the
    claim that it judges names an attempt that ended.
    """
    began = datetime.datetime.now(UTC).isoformat()
    holder = _marker(
        host=HERE, pid=os.getpid(), boot_id=BOOT, started_at=began, expires_in=7200
    )
    started = _started(began, host=HERE, pid=os.getpid(), boot_id=BOOT)
    _log(ds.base_dir, "HOLDER", [started])
    _ = _planted(work_dir, holder)
    real_read = entry_claim.read_inflight
    reads: list[Path] = []

    def read_then_let_the_holder_end(
        directory: Path, *, claim_name: str = INFLIGHT_MARKER_NAME
    ) -> InflightMarker | None:
        held = real_read(directory, claim_name=claim_name)
        reads.append(directory)
        if len(reads) == 1:
            (directory / INFLIGHT_MARKER_NAME).unlink()
            discard_if_empty(directory)
            _log(ds.base_dir, "HOLDER", [_finished(began)])
            after_the_end()
        return held

    monkeypatch.setattr(entry_claim, "read_inflight", read_then_let_the_holder_end)


def test_a_claim_released_while_it_is_judged_leaves_no_token_behind(
    ds: Dataset, ctx: JobContext, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work_dir = tmp_path / "root" / "seq"
    _holder_that_ends_while_it_is_judged(ds, work_dir, monkeypatch)

    taken = take_entry(ds, ctx, work_dir.parent, "seq", overwrite=False)

    assert taken is not None
    assert _tokens(work_dir) == []
    release_entry(work_dir, ctx.execution_id)
    discard_if_empty(work_dir)
    assert not work_dir.exists()


def test_a_claim_taken_while_its_last_holder_is_judged_is_left_to_its_taker(
    ds: Dataset, ctx: JobContext, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work_dir = tmp_path / "root" / "seq"
    next_holder = live_taker_of(_marker(host=HERE, boot_id=BOOT))
    _holder_that_ends_while_it_is_judged(
        ds,
        work_dir,
        monkeypatch,
        lambda: _planted(work_dir, next_holder) and None,
    )

    assert take_entry(ds, ctx, work_dir.parent, "seq", overwrite=False) is None

    assert read_inflight(work_dir) == next_holder
    assert _tokens(work_dir) == []


def _claims_that_change_once_judged(
    work_dir: Path, monkeypatch: pytest.MonkeyPatch, *, changes: int
) -> list[InflightMarker]:
    """Plant an expired claim that is replaced each time it is judged.

    The change number *changes* removes the claim instead, and later ones leave it.

    Returns:
        The claims judged, filled as it happens.
    """
    real_state = entry_claim.inflight_state
    judged: list[InflightMarker] = []

    def expired(number: int) -> InflightMarker:
        now = datetime.datetime.now(UTC)
        return _marker(f"OLD{number}", expires_in=-60, boot_id="", now=now)

    def judge_then_change(
        marker: InflightMarker | None,
        *,
        work_dir: Path,
        run_log_base: Path,
        execution_id: str,
    ) -> InflightState:
        state = real_state(
            marker,
            work_dir=work_dir,
            run_log_base=run_log_base,
            execution_id=execution_id,
        )
        if marker is not None and len(judged) < changes:
            judged.append(marker)
            (work_dir / INFLIGHT_MARKER_NAME).unlink()
            if len(judged) < changes:
                write_inflight(work_dir, expired(len(judged)))
        return state

    _ = _planted(work_dir, expired(0))
    monkeypatch.setattr(entry_claim, "inflight_state", judge_then_change)
    return judged


def test_a_claim_that_changes_on_two_passes_in_a_row_is_then_taken(
    ds: Dataset, ctx: JobContext, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work_dir = tmp_path / "root" / "seq"
    judged = _claims_that_change_once_judged(work_dir, monkeypatch, changes=2)

    taken = take_entry(ds, ctx, work_dir.parent, "seq", overwrite=False)

    assert [claim.execution_id for claim in judged] == ["OLD0", "OLD1"]
    assert taken is not None
    held = read_inflight(work_dir)
    assert held is not None and held.execution_id == ctx.execution_id
    assert _tokens(work_dir) == []


def test_a_claim_that_changes_on_every_pass_is_left_to_its_holder(
    ds: Dataset, ctx: JobContext, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work_dir = tmp_path / "root" / "seq"
    judged = _claims_that_change_once_judged(work_dir, monkeypatch, changes=100)

    assert take_entry(ds, ctx, work_dir.parent, "seq", overwrite=False) is None

    assert 2 < len(judged) < 10
    held = read_inflight(work_dir)
    assert held is not None and held.execution_id == f"OLD{len(judged)}"
    assert _tokens(work_dir) == []


def _take_as_entry(ds: Dataset, ctx: JobContext, work_dir: Path) -> object:
    return take_entry(ds, ctx, work_dir.parent, work_dir.name, overwrite=False)


def _take_as_slot(ds: Dataset, ctx: JobContext, work_dir: Path) -> object:
    return claim_slot(ds, ctx, work_dir, idle_seconds=60.0)


@pytest.mark.parametrize("take", [_take_as_entry, _take_as_slot])
def test_a_directory_that_its_last_holder_removes_is_made_again(
    take: Callable[[Dataset, JobContext, Path], object],
    ds: Dataset,
    ctx: JobContext,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    work_dir = tmp_path / "root" / "seq"
    work_dir.mkdir(parents=True)
    removed = remove_as_it_is_found(monkeypatch, work_dir)

    assert take(ds, ctx, work_dir) is not None

    assert removed == [work_dir]
    held = read_inflight(work_dir)
    assert held is not None and held.execution_id == ctx.execution_id


def test_take_entry_takes_over_a_holder_on_another_host_after_the_window_only(
    ds: Dataset, ctx: JobContext, tmp_path: Path
) -> None:
    run_root = tmp_path / "root"
    recent = _wall_marker(silent_for=WINDOW - 120, ds=ds)
    _ = _planted(run_root / "seq", recent)

    assert take_entry(ds, ctx, run_root, "seq", overwrite=False) is None
    held = read_inflight(run_root / "seq")
    assert held is not None and held.execution_id == "REMOTE"

    silent = _wall_marker(silent_for=WINDOW + 120, ds=ds)
    write_inflight(run_root / "seq", silent)

    taken = take_entry(ds, ctx, run_root, "seq", overwrite=False)
    assert taken is not None


def test_take_entry_leaves_an_alive_holder_past_its_expiry_alone(
    ds: Dataset, ctx: JobContext, tmp_path: Path
) -> None:
    run_root = tmp_path / "root"
    claim = _wall_marker(silent_for=30, ds=ds).model_copy(
        update={"expires_at": _at(7200, now=datetime.datetime.now(UTC))}
    )
    _ = _planted(run_root / "seq", claim)

    assert take_entry(ds, ctx, run_root, "seq", overwrite=False) is None


def test_take_entry_takes_over_an_expired_claim_through_a_token(
    ds: Dataset, ctx: JobContext, tmp_path: Path
) -> None:
    run_root = tmp_path / "root"
    expired = _marker("OLD", expires_in=-60, boot_id="", now=datetime.datetime.now(UTC))
    _ = _planted(run_root / "seq", expired)

    taken = take_entry(ds, ctx, run_root, "seq", overwrite=False)

    assert taken is not None
    assert len(_tokens(run_root / "seq")) == 1


def test_take_entry_takes_over_a_claim_whose_run_log_ended_through_a_token(
    ds: Dataset, ctx: JobContext, tmp_path: Path
) -> None:
    run_root = tmp_path / "root"
    _log(ds.base_dir, "REMOTE", [_started(_at(900)), _finished(_at(800))])
    _ = _planted(run_root / "seq", _marker("REMOTE"))

    taken = take_entry(ds, ctx, run_root, "seq", overwrite=False)

    assert taken is not None
    assert len(_tokens(run_root / "seq")) == 1


def test_take_entry_skips_an_entry_whose_token_a_taker_holds(
    ds: Dataset, ctx: JobContext, tmp_path: Path
) -> None:
    """Whoever created the token takes the claim, and a second taker reads it live."""
    run_root = tmp_path / "root"
    dead = _held_by_a_dead_process()
    work_dir = _planted(run_root / "seq", dead)
    first = take_entry(ds, ctx, run_root, "seq", overwrite=False)
    assert first is not None
    write_inflight(work_dir, dead)

    assert take_entry(ds, ctx, run_root, "seq", overwrite=False) is None
    held = read_inflight(work_dir)
    assert held is not None and held.execution_id == "DEAD"


def test_two_takers_of_one_dead_claim_cannot_both_win(
    ds: Dataset, tmp_path: Path
) -> None:
    run_root = tmp_path / "root"
    _ = _planted(run_root / "seq", _held_by_a_dead_process())
    barrier = threading.Barrier(2)
    outcomes: list[bool] = []
    lock = threading.Lock()

    def attempt() -> None:
        with job_context(ds, kind="feature", target="claims") as context:
            _ = barrier.wait(timeout=30)
            taken = take_entry(ds, context, run_root, "seq", overwrite=False)
            with lock:
                outcomes.append(taken is not None)
            _ = barrier.wait(timeout=30)

    threads = [threading.Thread(target=attempt) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)

    assert sorted(outcomes) == [False, True]
    assert len(_tokens(run_root / "seq")) == 1


def test_overwrite_keeps_the_claim_and_every_token(
    ds: Dataset, ctx: JobContext, tmp_path: Path
) -> None:
    run_root = tmp_path / "root"
    work_dir = _planted(
        run_root / "seq", _held_by_a_dead_process(), files=["stale.pv", "stale.csv"]
    )
    earlier = work_dir / ".mosaic-inflight.taken-OLDER.0123456789ab"
    _ = earlier.write_text("{}\n")
    (work_dir / "nested").mkdir()
    _ = (work_dir / "nested" / "stale.txt").write_text("work\n")

    taken = take_entry(ds, ctx, run_root, "seq", overwrite=True)

    assert taken is not None
    names = sorted(path.name for path in work_dir.iterdir())
    assert earlier in _tokens(work_dir)
    assert len(_tokens(work_dir)) == 2
    assert set(names) == {INFLIGHT_MARKER_NAME, *(t.name for t in _tokens(work_dir))}
    held = read_inflight(work_dir)
    assert held is not None and held.execution_id == ctx.execution_id


def test_overwrite_on_a_free_directory_clears_it_and_claims_it(
    ds: Dataset, ctx: JobContext, tmp_path: Path
) -> None:
    run_root = tmp_path / "root"
    (run_root / "seq").mkdir(parents=True)
    _ = (run_root / "seq" / "stale.pv").write_text("old\n")

    taken = take_entry(ds, ctx, run_root, "seq", overwrite=True)

    assert taken is not None
    assert sorted(path.name for path in (run_root / "seq").iterdir()) == [
        INFLIGHT_MARKER_NAME
    ]


def test_claim_run_root_takes_over_a_dead_holder_through_a_token(
    ds: Dataset, ctx: JobContext, tmp_path: Path
) -> None:
    run_root = _planted(tmp_path / "model", _held_by_a_dead_process())

    marker = claim_run_root(
        ds, ctx.execution_id, run_root, "train", 1800.0, doing="training"
    )

    held = read_inflight(run_root)
    assert held is not None and held.execution_id == marker.execution_id
    assert len(_tokens(run_root)) == 1


def test_claim_run_root_refuses_a_live_holder_on_another_host(
    ds: Dataset, ctx: JobContext, tmp_path: Path
) -> None:
    run_root = _planted(tmp_path / "model", _wall_marker(silent_for=30, ds=ds))

    with pytest.raises(RunRootHeld):
        _ = claim_run_root(
            ds, ctx.execution_id, run_root, "train", 1800.0, doing="training"
        )

    assert _tokens(run_root) == []


def test_claim_run_root_refuses_while_a_taker_holds_the_token(
    ds: Dataset, ctx: JobContext, tmp_path: Path
) -> None:
    dead = _held_by_a_dead_process()
    run_root = _planted(tmp_path / "model", dead)
    _ = claim_run_root(ds, "FIRST", run_root, "train", 1800.0, doing="training")
    write_inflight(run_root, dead)

    with pytest.raises(RunRootHeld):
        _ = claim_run_root(
            ds, ctx.execution_id, run_root, "train", 1800.0, doing="training"
        )


def test_the_trex_slot_is_taken_over_through_a_token(
    ds: Dataset, ctx: JobContext, tmp_path: Path
) -> None:
    from mosaic.tracking.trex.conversion_cache import claim_slot

    slot = _planted(tmp_path / "slot", _held_by_a_dead_process())

    marker = claim_slot(ds, ctx, slot, idle_seconds=1800.0)

    assert marker is not None
    held = read_inflight(slot)
    assert held is not None and held.execution_id == ctx.execution_id
    assert len(_tokens(slot)) == 1


def test_the_trex_slot_stays_with_a_live_holder(
    ds: Dataset, ctx: JobContext, tmp_path: Path
) -> None:
    from mosaic.tracking.trex.conversion_cache import claim_slot

    slot = _planted(tmp_path / "slot", _wall_marker(silent_for=30, ds=ds))

    assert claim_slot(ds, ctx, slot, idle_seconds=1800.0) is None
    assert _tokens(slot) == []


def test_a_live_process_of_another_execution_reads_live_beside_a_process_claim(
    ds: Dataset, ctx: JobContext, tmp_path: Path
) -> None:
    holder = _marker(ctx.execution_id, host=HERE, pid=os.getpid(), boot_id=BOOT)

    def state(marker: InflightMarker) -> InflightState:
        return inflight_state(
            marker,
            work_dir=tmp_path / "claimed",
            run_log_base=ds.base_dir,
            execution_id=ctx.execution_id,
        )

    assert state(live_taker_of(holder)) == "live"
    assert state(taker_of(holder)) == "dead", "another process of this id is over"


# --- Sweep ------------------------------------------------------------------


def _classified(
    ds: Dataset, directory: Path, *, now: datetime.datetime
) -> tuple[str, str]:
    entry = classify_entry(
        directory,
        root_key="trex",
        run_id="trex.1.0-aaaa",
        entry="seq",
        run_log_base=ds.base_dir,
        execution_id="SWEEPER",
        rowed=True,
        promoted=False,
        max_age_days=14.0,
        now=now,
    )
    return entry.verdict, entry.detail


def test_sweep_reads_a_dead_claim_on_this_host_as_an_expired_claim(
    ds: Dataset, tmp_path: Path
) -> None:
    directory = _planted(tmp_path / "seq", _held_by_a_dead_process())

    assert _classified(ds, directory, now=NOW) == ("expired_claim", "claim is dead")


def test_sweep_deletes_another_hosts_claim_only_past_the_window_and_the_limit(
    ds: Dataset, tmp_path: Path
) -> None:
    claim = _marker("REMOTE")
    directory = _planted(tmp_path / "seq", claim)

    _log(ds.base_dir, "REMOTE", [_started(_at(9000)), _alive(_at(WINDOW + 60))])
    assert _classified(ds, directory, now=NOW)[0] == "inflight"

    _log(
        ds.base_dir,
        "REMOTE",
        [_started(_at(9000)), _alive(_at(WINDOW + LIMIT - 60))],
    )
    assert _classified(ds, directory, now=NOW)[0] == "inflight"

    _log(
        ds.base_dir,
        "REMOTE2",
        [_started(_at(9000)), _alive(_at(WINDOW + LIMIT + 60))],
    )
    past = _marker("REMOTE2")
    write_inflight(directory, past)
    assert _classified(ds, directory, now=NOW) == ("expired_claim", "claim is dead")


def test_sweep_waits_the_configured_visibility_limit(
    ds: Dataset, tmp_path: Path
) -> None:
    directory = _planted(tmp_path / "seq", _marker("REMOTE"))
    _log(ds.base_dir, "REMOTE", [_started(_at(9000)), _alive(_at(WINDOW + 120))])

    with visibility_limit(60.0):
        assert _classified(ds, directory, now=NOW)[0] == "expired_claim"
    with visibility_limit(600.0):
        assert _classified(ds, directory, now=NOW)[0] == "inflight"


def test_sweep_leaves_a_live_claim_alone(ds: Dataset, tmp_path: Path) -> None:
    directory = _planted(tmp_path / "seq", _marker("REMOTE"))
    _log(ds.base_dir, "REMOTE", [_started(_at(900)), _alive(_at(10))])

    assert _classified(ds, directory, now=NOW)[0] == "inflight"


# --- A claim file that cannot be read ----------------------------------------


def test_a_claim_file_that_cannot_be_read_reads_live(tmp_path: Path) -> None:
    assert _state(tmp_path, UNREAD_CLAIM) == "live"
    assert _state(tmp_path, UNREAD_CLAIM, execution_id="") == "live"


def test_a_claim_file_that_is_absent_reads_free(tmp_path: Path) -> None:
    assert _state(tmp_path, read_inflight(tmp_path)) == "free"


def test_a_marker_that_parses_reads_as_before(tmp_path: Path) -> None:
    assert _state(tmp_path, _marker(expires_in=-60)) == "expired"
    assert _state(tmp_path, _marker(expires_in=60)) == "live"
    assert _state(tmp_path, InflightMarker()) == "expired"


@pytest.fixture(params=["unreadable", "unparsable"])
def unread_claim(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> str:
    """Make every claim file of the test read as one that cannot be read."""
    kind = str(request.param)
    if kind == "unreadable":
        _ = failing_claim_reads(monkeypatch)
    else:
        unwaited_claim_reads(monkeypatch)
    return kind


def _unread_directory(directory: Path, kind: str) -> Path:
    """A claimed directory whose claim file is garbage, for *kind* ``unparsable``."""
    directory.mkdir(parents=True, exist_ok=True)
    _ = (directory / INFLIGHT_MARKER_NAME).write_text(
        '{"execution_id": "HOLD' if kind == "unparsable" else "{}"
    )
    return directory


def test_take_entry_does_not_take_an_entry_whose_claim_cannot_be_read(
    ds: Dataset, ctx: JobContext, tmp_path: Path, unread_claim: str
) -> None:
    run_root = tmp_path / "root"
    work_dir = _unread_directory(run_root / "seq", unread_claim)
    before = (work_dir / INFLIGHT_MARKER_NAME).read_bytes()

    assert take_entry(ds, ctx, run_root, "seq", overwrite=False) is None

    assert (work_dir / INFLIGHT_MARKER_NAME).read_bytes() == before
    assert _tokens(work_dir) == []


def test_claim_run_root_refuses_a_root_whose_claim_cannot_be_read(
    ds: Dataset, ctx: JobContext, tmp_path: Path, unread_claim: str
) -> None:
    run_root = _unread_directory(tmp_path / "root", unread_claim)

    with pytest.raises(RunRootHeld):
        _ = claim_run_root(
            ds, ctx.execution_id, run_root, "train", 1800.0, doing="training"
        )

    assert _tokens(run_root) == []


def test_sweep_keeps_a_directory_whose_claim_cannot_be_read_inflight(
    ds: Dataset, tmp_path: Path, unread_claim: str
) -> None:
    directory = _unread_directory(tmp_path / "seq", unread_claim)

    verdict = _classified(ds, directory, now=NOW)

    assert verdict == ("inflight", "held by a live execution")
    assert (directory / INFLIGHT_MARKER_NAME).exists()


def test_a_claim_whose_read_fails_once_is_judged_by_what_the_retry_reads(
    ds: Dataset, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = _planted(tmp_path / "seq", _held_by_a_dead_process())
    failed = failing_claim_reads(monkeypatch, times=1)

    verdict = _classified(ds, directory, now=NOW)

    assert verdict == ("expired_claim", "claim is dead")
    assert len(failed) == 1


# --- Claim files -------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "claim_file"),
    [
        (INFLIGHT_MARKER_NAME, True),
        (".mosaic-inflight.taken-01ABC.0123456789ab", True),
        (".mosaic-convert.json", False),
        (".mosaic-train", False),
        ("inflight.json", False),
        (".mosaic-inflight.json.tmp", False),
        ("out.pv", False),
    ],
)
def test_a_claim_file_is_the_marker_or_a_takeover_token(
    name: str, claim_file: bool
) -> None:
    assert is_claim_file(name) is claim_file


def test_emptying_a_claimed_run_root_keeps_the_marker_and_every_token(
    tmp_path: Path,
) -> None:
    token = ".mosaic-inflight.taken-01ABC.0123456789ab"
    root = _planted(tmp_path / "root", _marker(), files=["stale.pt", token])
    (root / "nested").mkdir()
    _ = (root / "nested" / "stale.txt").write_text("work\n")

    empty_claimed_run_root(root)

    assert sorted(path.name for path in root.iterdir()) == sorted(
        [INFLIGHT_MARKER_NAME, token]
    )


def test_emptying_a_run_root_skips_a_file_that_is_gone_before_it_is_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A writer that waits for a file here creates and removes a temporary file of
    its own, which can leave the root after it was listed."""
    root = _planted(tmp_path / "root", _marker(), files=["passing"])

    def judged_after_its_owner_removed_it(name: str) -> bool:
        if name == "passing":
            (root / name).unlink()
        return is_claim_file(name)

    monkeypatch.setattr(entry_claim, "is_claim_file", judged_after_its_owner_removed_it)

    empty_claimed_run_root(root)

    assert [path.name for path in root.iterdir()] == [INFLIGHT_MARKER_NAME]

"""The lease that a request's driver holds, and when it reads live."""

from __future__ import annotations

import datetime
import json
import os
from collections.abc import Callable
from pathlib import Path

import pytest

from mosaic.core.pipeline import _utils as pipeline_utils
from mosaic.core.pipeline.error_envelope import error_envelope
from mosaic.core.pipeline.graph import (
    DRIVER_LEASE_GRACE_SECONDS,
    DriverLease,
    STALE_STEP_SECONDS,
    DriverRunning,
    LeaseKeeper,
    LeaseLost,
    LeaseNotRefreshed,
    RequestRollup,
    StepAttempt,
    driver_alive,
    driver_lease_path,
    lease_is_live,
    lease_step_may_run,
    live_step_process,
    read_driver_lease,
    release_driver_lease,
    take_driver_lease,
)
from mosaic.core.pipeline.graph import driver_lease as driver_lease_module
from mosaic.runlog import parse_instant
from tests.helpers import (
    exited_pid,
    in_pid_namespace,
    wait_for,
    write_driver_lease,
)


def test_a_request_without_a_lease_has_no_driver(tmp_path: Path) -> None:
    assert driver_alive(tmp_path, "R1") is None


def test_a_taken_lease_names_this_process_and_reads_live(tmp_path: Path) -> None:
    lease = take_driver_lease(tmp_path, "R1")

    assert (lease.request_id, lease.pid) == ("R1", os.getpid())
    assert read_driver_lease(tmp_path, "R1") == lease
    assert driver_alive(tmp_path, "R1") is True


def test_a_live_lease_refuses_a_second_driver_as_a_conflict(tmp_path: Path) -> None:
    held = take_driver_lease(tmp_path, "R1")

    with pytest.raises(DriverRunning) as raised:
        _ = take_driver_lease(tmp_path, "R1")

    envelope = error_envelope(raised.value)
    assert envelope.kind == "conflict"
    assert envelope.detail == {
        "request_id": "R1",
        "host": held.host,
        "pid": held.pid,
        "refreshed_at": held.refreshed_at,
    }


def test_a_lease_not_refreshed_within_the_grace_is_stale(tmp_path: Path) -> None:
    lease = write_driver_lease(tmp_path, "R1", stale=False)
    refreshed = parse_instant(lease.refreshed_at)
    assert refreshed is not None
    late = refreshed + datetime.timedelta(seconds=DRIVER_LEASE_GRACE_SECONDS + 1)

    assert lease_is_live(lease, now=refreshed)
    assert not lease_is_live(lease, now=late)


def test_a_lease_whose_process_is_gone_from_this_host_is_stale(
    tmp_path: Path,
) -> None:
    lease = write_driver_lease(tmp_path, "R1", stale=False)
    gone = lease.model_copy(update={"pid": exited_pid()})

    assert not lease_is_live(gone)


def test_a_stale_lease_is_taken_over(tmp_path: Path) -> None:
    _ = write_driver_lease(tmp_path, "R1", stale=True)
    assert driver_alive(tmp_path, "R1") is False

    lease = take_driver_lease(tmp_path, "R1")

    assert read_driver_lease(tmp_path, "R1") == lease
    assert driver_alive(tmp_path, "R1") is True


def test_a_lease_is_released_only_by_its_holder(tmp_path: Path) -> None:
    lease = take_driver_lease(tmp_path, "R1")
    other = lease.model_copy(update={"pid": lease.pid + 1})

    release_driver_lease(tmp_path, other)
    assert driver_lease_path(tmp_path, "R1").exists()

    release_driver_lease(tmp_path, lease)
    assert not driver_lease_path(tmp_path, "R1").exists()


def test_the_keeper_refreshes_the_lease_until_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(driver_lease_module, "DRIVER_LEASE_REFRESH_SECONDS", 0.05)
    lease = write_driver_lease(tmp_path, "R1", stale=True)
    keeper = LeaseKeeper(tmp_path, lease)

    keeper.start()
    wait_for(lambda: driver_alive(tmp_path, "R1") is True, 5.0, "never refreshed")
    keeper.stop()

    refreshed = read_driver_lease(tmp_path, "R1")
    assert refreshed is not None
    assert (refreshed.pid, refreshed.started_at) == (lease.pid, lease.started_at)


def test_the_keeper_reports_a_failed_refresh_and_refreshes_again(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(driver_lease_module, "DRIVER_LEASE_REFRESH_SECONDS", 0.05)
    write = pipeline_utils.atomic_write
    failures = [OSError("the mount went away")]

    def fail_once(path: Path, writer: Callable[[Path], object]) -> None:
        if failures:
            raise failures.pop()
        write(path, writer)

    monkeypatch.setattr(pipeline_utils, "atomic_write", fail_once)
    lease = write_driver_lease(tmp_path, "R1", stale=True)
    keeper = LeaseKeeper(tmp_path, lease)

    keeper.start()
    wait_for(lambda: driver_alive(tmp_path, "R1") is True, 5.0, "never refreshed")
    assert keeper.refreshing
    keeper.stop()

    assert failures == []
    assert "the mount went away" in capfd.readouterr().err


def test_a_driver_stops_once_its_lease_goes_unrefreshed_too_long(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(driver_lease_module, "DRIVER_LEASE_REFRESH_SECONDS", 0.05)
    monkeypatch.setattr(
        driver_lease_module, "DRIVER_LEASE_UNREFRESHED_LIMIT_SECONDS", 0.3
    )

    def always_fail(path: Path, writer: Callable[[Path], object]) -> None:
        raise OSError("the mount went away")

    monkeypatch.setattr(pipeline_utils, "atomic_write", always_fail)
    lease = take_driver_lease(tmp_path, "R1")
    keeper = LeaseKeeper(tmp_path, lease)
    keeper.start()

    def refused() -> bool:
        try:
            keeper.ensure_held()
        except LeaseNotRefreshed:
            return True
        return False

    wait_for(refused, 5.0, "the driver kept running on an unrefreshed lease")
    keeper.stop()
    with pytest.raises(LeaseNotRefreshed) as raised:
        keeper.ensure_held()
    envelope = error_envelope(raised.value)
    assert envelope.kind == "conflict"
    assert envelope.detail == {
        "request_id": "R1",
        "refreshed_at": lease.refreshed_at,
        "error": "OSError: the mount went away",
    }


def test_the_keeper_stops_once_another_driver_holds_the_lease(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(driver_lease_module, "DRIVER_LEASE_REFRESH_SECONDS", 0.05)
    lease = take_driver_lease(tmp_path, "R1")
    keeper = LeaseKeeper(tmp_path, lease)
    other = lease.model_copy(update={"pid": lease.pid + 1})
    _ = driver_lease_path(tmp_path, "R1").write_text(
        other.model_dump_json(), encoding="utf-8"
    )

    keeper.start()
    wait_for(lambda: not keeper.refreshing, 5.0, "the keeper kept refreshing")

    assert read_driver_lease(tmp_path, "R1") == other
    keeper.stop()


def test_a_lease_taken_again_by_the_same_process_is_another_holder(
    tmp_path: Path,
) -> None:
    first = write_driver_lease(tmp_path, "R1", stale=True)
    second = take_driver_lease(tmp_path, "R1")

    assert second.pid == first.pid
    assert not second.same_holder(first)
    release_driver_lease(tmp_path, first)
    assert read_driver_lease(tmp_path, "R1") == second


def test_a_driver_learns_that_its_lease_was_taken_over_or_deleted(
    tmp_path: Path,
) -> None:
    lease = take_driver_lease(tmp_path, "R1")
    keeper = LeaseKeeper(tmp_path, lease)
    keeper.ensure_held()

    other = lease.model_copy(update={"pid": lease.pid + 1})
    _ = driver_lease_path(tmp_path, "R1").write_text(
        other.model_dump_json(), encoding="utf-8"
    )
    with pytest.raises(DriverRunning) as raised:
        keeper.ensure_held()
    assert raised.value.lease == other

    driver_lease_path(tmp_path, "R1").unlink()
    with pytest.raises(LeaseLost) as lost:
        keeper.ensure_held()
    assert error_envelope(lost.value).kind == "conflict"


def test_the_lease_names_the_running_step_until_it_is_cleared(
    tmp_path: Path,
) -> None:
    lease = take_driver_lease(tmp_path, "R1")
    keeper = LeaseKeeper(tmp_path, lease)

    keeper.record_step("speed", 4242)
    named = read_driver_lease(tmp_path, "R1")
    keeper.record_step("", 0)
    cleared = read_driver_lease(tmp_path, "R1")

    assert named is not None and (named.step_id, named.step_pid) == ("speed", 4242)
    assert named.same_holder(lease)
    assert cleared is not None and (cleared.step_id, cleared.step_pid) == ("", 0)


def test_the_lease_names_the_step_the_driver_waits_for_a_card_until_a_step_starts(
    tmp_path: Path,
) -> None:
    lease = take_driver_lease(tmp_path, "R1")
    keeper = LeaseKeeper(tmp_path, lease)

    keeper.record_gpu_wait("train")
    waiting = read_driver_lease(tmp_path, "R1")
    keeper.record_step("train", 4242)
    started = read_driver_lease(tmp_path, "R1")

    assert waiting is not None and waiting.same_holder(lease)
    assert (waiting.gpu_wait_step, waiting.step_id) == ("train", "")
    assert started is not None
    assert (started.gpu_wait_step, started.step_id) == ("", "train")


def test_a_lease_file_without_the_wait_reads_no_wait(tmp_path: Path) -> None:
    lease = take_driver_lease(tmp_path, "R1")
    path = driver_lease_path(tmp_path, "R1")
    document = json.loads(path.read_text(encoding="utf-8"))
    del document["gpu_wait_step"]
    _ = path.write_text(json.dumps(document), encoding="utf-8")

    read = read_driver_lease(tmp_path, "R1")

    assert read == lease
    assert read is not None and read.gpu_wait_step == ""


def test_a_stalled_driver_does_not_overwrite_the_lease_that_replaced_its_own(
    tmp_path: Path,
) -> None:
    stalled = write_driver_lease(tmp_path, "R1", stale=True)
    keeper = LeaseKeeper(tmp_path, stalled)
    taken = take_driver_lease(tmp_path, "R1")

    keeper.record_step("speed", 4242)

    assert read_driver_lease(tmp_path, "R1") == taken


def test_a_stale_other_host_lease_naming_an_unstarted_step_is_dead_after_the_window(
    tmp_path: Path,
) -> None:
    """A step on another host that has not written its run-log yet."""
    lease = write_driver_lease(
        tmp_path,
        "R1",
        stale=True,
        host="another-host.invalid",
        step_id="speed",
        step_pid=7,
    )
    refreshed = parse_instant(lease.refreshed_at)
    assert refreshed is not None
    rollup = RequestRollup(
        request_id="R1",
        status="running",
        steps=(StepAttempt(step_id="speed", execution_id="E1"),),
    )
    within = refreshed + datetime.timedelta(seconds=STALE_STEP_SECONDS - 1)
    after = refreshed + datetime.timedelta(seconds=STALE_STEP_SECONDS + 1)

    running = live_step_process(rollup, lease, now=within)

    assert running is not None
    assert (running.step_id, running.pid, running.liveness) == (
        "speed",
        7,
        "unknown",
    )
    assert live_step_process(rollup, lease, now=after) is None


def test_a_stale_other_host_lease_follows_the_window_the_run_logs_declare(
    tmp_path: Path,
) -> None:
    """A site that raises the liveness interval does not read a step dead early."""
    lease = write_driver_lease(
        tmp_path,
        "R1",
        stale=True,
        host="another-host.invalid",
        step_id="speed",
        step_pid=7,
    )
    refreshed = parse_instant(lease.refreshed_at)
    assert refreshed is not None
    earlier = StepAttempt(
        step_id="load",
        execution_id="E0",
        status="finished",
        liveness_interval=300.0,
    )
    unstarted = StepAttempt(step_id="speed", execution_id="E1")
    rollup = RequestRollup(
        request_id="R1", status="running", steps=(earlier, unstarted)
    )
    declared = 10 * 300.0
    within = refreshed + datetime.timedelta(seconds=declared - 1)
    after = refreshed + datetime.timedelta(seconds=declared + 1)

    assert live_step_process(rollup, lease, now=within) is not None
    assert live_step_process(rollup, lease, now=after) is None
    assert lease_step_may_run(lease, (earlier, unstarted), now=within)
    assert not lease_step_may_run(lease, (earlier, unstarted), now=after)
    assert not lease_step_may_run(
        lease, (unstarted,), now=refreshed + datetime.timedelta(seconds=601)
    )


def test_an_in_process_lease_says_so(tmp_path: Path) -> None:
    lease = take_driver_lease(tmp_path, "R1", in_process=True)

    assert lease.in_process
    assert read_driver_lease(tmp_path, "R1") == lease
    release_driver_lease(tmp_path, lease)
    assert not take_driver_lease(tmp_path, "R2").in_process


HERE_NAMESPACE = "pid:[4026531836]"
OTHER_NAMESPACE = "pid:[4026532999]"


def test_a_taken_lease_records_the_pid_namespace_of_its_process(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    in_pid_namespace(monkeypatch, HERE_NAMESPACE)

    lease = take_driver_lease(tmp_path, "R1")

    assert lease.pid_ns == HERE_NAMESPACE
    held = read_driver_lease(tmp_path, "R1")
    assert held is not None
    assert held.pid_ns == HERE_NAMESPACE


def test_a_lease_of_another_pid_namespace_is_not_judged_by_its_pid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its pid names a process of another container, so only its refresh counts."""
    in_pid_namespace(monkeypatch, HERE_NAMESPACE)
    fresh = write_driver_lease(
        tmp_path, "R1", stale=False, pid=exited_pid(), pid_ns=OTHER_NAMESPACE
    )
    old = write_driver_lease(
        tmp_path, "R2", stale=True, pid=os.getpid(), pid_ns=OTHER_NAMESPACE
    )

    assert lease_is_live(fresh)
    assert not lease_is_live(old)


def test_a_lease_of_this_pid_namespace_is_judged_by_its_pid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    in_pid_namespace(monkeypatch, HERE_NAMESPACE)
    gone = write_driver_lease(
        tmp_path, "R1", stale=False, pid=exited_pid(), pid_ns=HERE_NAMESPACE
    )
    running = write_driver_lease(tmp_path, "R2", stale=False, pid_ns=HERE_NAMESPACE)

    assert not lease_is_live(gone)
    assert lease_is_live(running)


def test_a_lease_without_a_pid_namespace_is_judged_by_its_pid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A lease of an older release records none and matches any namespace."""
    in_pid_namespace(monkeypatch, HERE_NAMESPACE)
    gone = write_driver_lease(tmp_path, "R1", stale=False, pid=exited_pid())

    assert gone.pid_ns == ""
    assert not lease_is_live(gone)
    assert (
        DriverLease.model_validate_json(gone.model_dump_json(exclude={"pid_ns"})).pid_ns
        == ""
    )


def test_a_step_of_another_pid_namespace_is_judged_as_one_of_another_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The pid of its lease is not looked up here, and the liveness window decides."""
    in_pid_namespace(monkeypatch, HERE_NAMESPACE)
    unstarted = (StepAttempt(step_id="speed", execution_id="E1"),)
    elsewhere = write_driver_lease(
        tmp_path,
        "R1",
        stale=False,
        step_id="speed",
        step_pid=exited_pid(),
        pid_ns=OTHER_NAMESPACE,
    )
    here = elsewhere.model_copy(update={"pid_ns": HERE_NAMESPACE})
    unrecorded = elsewhere.model_copy(update={"pid_ns": ""})
    rollup = RequestRollup(request_id="R1", status="running", steps=unstarted)

    assert lease_step_may_run(elsewhere, unstarted)
    assert not lease_step_may_run(here, unstarted)
    assert not lease_step_may_run(unrecorded, unstarted)
    running = live_step_process(rollup, elsewhere)
    assert running is not None
    assert running.liveness == "unknown"
    assert live_step_process(rollup, here) is None

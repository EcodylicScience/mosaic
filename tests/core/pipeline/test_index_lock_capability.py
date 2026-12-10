"""Telling "this mount will not lock" from "someone else holds it".

The two look identical from a poll loop -- both surface as OSError from a
non-blocking lock attempt -- so a loop that treats refusal as contention spins
the whole 60s timeout on every index write and then reports a competing writer
that does not exist, sending a reader to look for a wedged process.

What must never happen is the opposite mistake: concluding "unsupported" and
writing unlocked, which is the lost update the whole module exists to prevent.
"""

from __future__ import annotations

import errno
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from mosaic.core.pipeline import index_lock as lock_module
from mosaic.core.pipeline.index_lock import (
    IndexLockTimeout,
    IndexLockUnsupported,
    attempt_lock,
    index_lock,
    probe_lock_support,
)
from tests.helpers import nfs_mountinfo_line


def _refusing(code: int):
    def _refuse(fd: int) -> None:
        raise OSError(code, "refused")

    return _refuse


def test_an_unlockable_mount_fails_fast_and_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Not after the timeout, and not blaming another writer."""
    monkeypatch.setattr(lock_module, "try_lock_exclusive", _refusing(errno.ENOLCK))

    with pytest.raises(IndexLockUnsupported, match="does not support locking"):
        with index_lock(tmp_path / "index.csv", timeout=30.0):
            pass


@pytest.mark.parametrize(
    "code", [errno.ENOLCK, errno.EOPNOTSUPP, errno.ENOSYS, errno.EINVAL]
)
def test_every_unsupported_errno_is_recognised(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: int
) -> None:
    monkeypatch.setattr(lock_module, "try_lock_exclusive", _refusing(code))

    with pytest.raises(IndexLockUnsupported):
        with index_lock(tmp_path / "index.csv", timeout=0.05):
            pass


def test_contention_is_still_contention(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """EAGAIN means someone holds it, and waiting is exactly the right response.

    Misreading this as "unsupported" would turn every busy moment into a refusal
    to write at all.
    """
    monkeypatch.setattr(lock_module, "try_lock_exclusive", _refusing(errno.EAGAIN))

    with pytest.raises(IndexLockTimeout):
        with index_lock(tmp_path / "index.csv", timeout=0.05):
            pass


# Attempts 0.1 s apart over the 1 s bound, with room for a slow start.
_RETRIES_WITHIN_THE_BOUND = 25


def _report_nfs_mount(monkeypatch: pytest.MonkeyPatch, directory: Path) -> None:
    """Make mountinfo say that *directory* is an NFS mount of its own."""
    mountinfo = nfs_mountinfo_line(directory.resolve())
    monkeypatch.setattr(lock_module, "_read_mountinfo", lambda: mountinfo)


def test_an_unexpected_errno_that_persists_is_an_unsupported_mount(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """EIO on every attempt for a second fails then, naming the mount and the errno.

    Guessing "unsupported" from one unfamiliar error would refuse a mount that
    recovers, and waiting out the timeout would blame a writer that does not exist.
    """
    attempts: list[int] = []

    def refuse(fd: int) -> None:
        attempts.append(fd)
        if len(attempts) > _RETRIES_WITHIN_THE_BOUND:
            raise AssertionError("the lock was still being retried past its bound")
        raise OSError(errno.EIO, "refused")

    monkeypatch.setattr(lock_module, "try_lock_exclusive", refuse)
    _report_nfs_mount(monkeypatch, tmp_path)

    started = time.monotonic()
    with pytest.raises(IndexLockUnsupported) as refused:
        with index_lock(tmp_path / "index.csv", timeout=30.0):
            pass

    assert time.monotonic() - started < 2.0
    message = str(refused.value)
    assert str(tmp_path.resolve()) in message
    assert "nfs4" in message
    assert "EIO" in message
    assert "cannot be serialized" in message


def test_the_refusal_of_slow_failing_attempts_reports_the_measured_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A lock call on a hard NFS mount can block a minute before it fails with EIO.

    The message gives the time the attempts took from before the first one, not the
    1 s after which the failure is read as persistent.
    """
    now = 1000.0

    def advance(seconds: float) -> None:
        nonlocal now
        now += seconds

    def slow_failure() -> None:
        advance(31.0)
        raise OSError(errno.EIO, "refused")

    monkeypatch.setattr(
        lock_module,
        "time",
        SimpleNamespace(monotonic=lambda: now, sleep=advance),
    )

    with pytest.raises(IndexLockUnsupported) as refused:
        attempt_lock(tmp_path / "index.csv.lock", slow_failure)

    message = str(refused.value)
    assert "failed every lock attempt with EIO" in message
    assert "the attempts took 62 s" in message
    assert "for 1 s" not in message


def test_unexpected_failures_are_retried_for_a_second_from_the_first_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Attempts 0.2 s long and 0.1 s apart fail at 0.2, 0.5, 0.8, 1.1 and 1.4 s.

    The fifth is the first to find 1 s gone since the first failure.
    """
    now = 0.0
    attempts = 0

    def advance(seconds: float) -> None:
        nonlocal now
        now += seconds

    def failing() -> None:
        nonlocal attempts
        attempts += 1
        if attempts > 20:
            raise AssertionError("the lock was still being retried past its bound")
        advance(0.2)
        raise OSError(errno.EIO, "refused")

    monkeypatch.setattr(
        lock_module,
        "time",
        SimpleNamespace(monotonic=lambda: now, sleep=advance),
    )

    with pytest.raises(IndexLockUnsupported, match="the attempts took 1 s"):
        attempt_lock(tmp_path / "index.csv.lock", failing)

    assert attempts == 5


def test_an_unexpected_errno_that_clears_within_the_bound_acquires(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    attempts: list[int] = []

    def refuse_once(fd: int) -> None:
        attempts.append(fd)
        if len(attempts) == 1:
            raise OSError(errno.EIO, "refused")

    monkeypatch.setattr(lock_module, "try_lock_exclusive", refuse_once)

    with index_lock(tmp_path / "index.csv", timeout=30.0):
        pass

    assert len(attempts) == 2


def test_an_unexpected_errno_that_clears_into_contention_waits_for_the_holder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """EIO and EAGAIN alternate: neither is persistent, so the timeout ends it.

    The timeout names the errno that was not contention and no competing writer.
    """
    attempts: list[int] = []

    def alternate(fd: int) -> None:
        attempts.append(fd)
        raise OSError(errno.EIO if len(attempts) % 2 else errno.EAGAIN, "refused")

    monkeypatch.setattr(lock_module, "try_lock_exclusive", alternate)

    with pytest.raises(IndexLockTimeout) as refused:
        with index_lock(tmp_path / "index.csv", timeout=0.5):
            pass

    message = str(refused.value)
    assert "EIO" in message
    assert "Another writer" not in message


def test_a_timeout_after_contention_alone_names_a_competing_writer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(lock_module, "try_lock_exclusive", _refusing(errno.EAGAIN))

    with pytest.raises(IndexLockTimeout, match="Another writer"):
        with index_lock(tmp_path / "index.csv", timeout=0.05):
            pass


def test_a_working_mount_probes_clean(tmp_path: Path) -> None:
    probe_lock_support(tmp_path)


def test_the_probe_refuses_an_unlockable_mount(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """For a caller that wants to know at load rather than minutes into a run."""
    monkeypatch.setattr(lock_module, "try_lock_exclusive", _refusing(errno.ENOLCK))

    with pytest.raises(IndexLockUnsupported):
        probe_lock_support(tmp_path)


def test_the_probe_leaves_nothing_behind(tmp_path: Path) -> None:
    """Safe to remove where a live index lock is not: nothing else knows the name."""
    before = set(tmp_path.iterdir())

    probe_lock_support(tmp_path)

    assert set(tmp_path.iterdir()) == before


def test_locking_still_works_normally(tmp_path: Path) -> None:
    """The negative half: none of this changes a working mount."""
    index = tmp_path / "index.csv"
    with index_lock(index):
        with index_lock(index):  # re-entrant within one thread
            pass
    assert index.exists()

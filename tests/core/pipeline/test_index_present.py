"""A reader looks again for a tracked index before it takes it for absent.

A rename that replaces an index on a CIFS mount can leave its path absent for a
moment, so ``index_present`` waits for a tracked one and answers at once for one
that no record names.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from mosaic.core.pipeline import verified_view
from mosaic.core.pipeline.generations import GenerationBuild
from mosaic.core.pipeline.publish_temp import REPLACE_RETRY_SECONDS
from mosaic.core.pipeline.verified_view import (
    ReadNotYetVerified,
    VerifiedView,
    bounded_reads,
    display_reads,
    index_present,
)
from mosaic.core.pipeline.visibility import OsView
from tests.helpers import INDEX_NAME, Appending, SteppedClock, commit_over


@pytest.fixture
def index(tmp_path: Path) -> Path:
    path = tmp_path / INDEX_NAME
    path.parent.mkdir(parents=True)
    return path


def _lost_tracked_index(root: Path, index: Path) -> bytes:
    """Track *index*, remove it, and return the bytes it held."""
    _ = commit_over(OsView(), root, index, Appending("s"), SteppedClock())
    data = index.read_bytes()
    index.unlink()
    return data


def test_a_tracked_index_that_comes_back_is_present(
    tmp_path: Path, index: Path
) -> None:
    data = _lost_tracked_index(tmp_path, index)
    clock = SteppedClock()

    def sleep(seconds: float) -> None:
        clock.sleep(seconds)
        if len(clock.sleeps) == 2:
            _ = index.write_bytes(data)

    assert index_present(index, clock=clock, sleep=sleep)
    assert len(clock.sleeps) == 2


def test_a_tracked_index_that_stays_gone_is_absent_after_the_bound(
    tmp_path: Path, index: Path
) -> None:
    _ = _lost_tracked_index(tmp_path, index)
    clock = SteppedClock()

    assert not index_present(index, clock=clock, sleep=clock.sleep)
    assert REPLACE_RETRY_SECONDS <= clock.now < REPLACE_RETRY_SECONDS + 2.0


def test_an_untracked_index_that_is_absent_is_not_waited_for(index: Path) -> None:
    clock = SteppedClock()

    assert not index_present(index, clock=clock, sleep=clock.sleep)
    assert clock.sleeps == []


def test_a_display_read_does_not_wait(tmp_path: Path, index: Path) -> None:
    _ = _lost_tracked_index(tmp_path, index)
    clock = SteppedClock()

    with display_reads():
        assert not index_present(index, clock=clock, sleep=clock.sleep)

    assert clock.sleeps == []


def test_a_tracked_index_whose_record_holds_no_bytes_is_not_waited_for(
    tmp_path: Path, index: Path
) -> None:
    _ = commit_over(
        OsView(),
        tmp_path,
        index,
        lambda base: GenerationBuild(
            None, None, sidecars={"features/speed/params.json": b"{}"}
        ),
        SteppedClock(),
    )
    assert not index.exists()
    clock = SteppedClock()

    assert not index_present(index, clock=clock, sleep=clock.sleep)
    assert clock.sleeps == []


def test_a_lost_index_is_waited_for_once(tmp_path: Path, index: Path) -> None:
    _ = _lost_tracked_index(tmp_path, index)
    clock = SteppedClock()
    assert not index_present(index, clock=clock, sleep=clock.sleep)
    waited = len(clock.sleeps)

    assert not index_present(index, clock=clock, sleep=clock.sleep)

    assert len(clock.sleeps) == waited


def test_an_index_that_came_back_and_vanished_again_is_waited_for_again(
    tmp_path: Path, index: Path
) -> None:
    data = _lost_tracked_index(tmp_path, index)
    clock = SteppedClock()
    assert not index_present(index, clock=clock, sleep=clock.sleep)
    _ = index.write_bytes(data)
    assert index_present(index, clock=clock, sleep=clock.sleep)
    index.unlink()
    waited = len(clock.sleeps)

    assert not index_present(index, clock=clock, sleep=clock.sleep)

    assert len(clock.sleeps) > waited


def test_a_bounded_read_raises_at_its_deadline_and_the_first_sight_carries_over(
    tmp_path: Path, index: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ = _lost_tracked_index(tmp_path, index)
    clock = SteppedClock()
    started = clock.now

    with bounded_reads(started + 5.0), pytest.raises(ReadNotYetVerified) as raised:
        _ = index_present(index, clock=clock, sleep=clock.sleep)

    assert clock.now == pytest.approx(started + 5.0)

    # Another process, past the wait that counts from the first sight.
    monkeypatch.setattr(verified_view, "_PROCESS", VerifiedView())
    clock.sleep(REPLACE_RETRY_SECONDS)
    slept = len(clock.sleeps)
    with bounded_reads(
        clock.now + 5.0,
        unverified_since=raised.value.unverified_since,
        unverified_digest=raised.value.digest,
    ):
        assert not index_present(index, clock=clock, sleep=clock.sleep)

    assert len(clock.sleeps) == slept


def test_the_first_sight_of_one_absent_index_does_not_shorten_the_wait_for_another(
    tmp_path: Path, index: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ = _lost_tracked_index(tmp_path, index)
    other = tmp_path / "features/other/index.csv"
    other.parent.mkdir(parents=True)
    _ = _lost_tracked_index(tmp_path, other)
    clock = SteppedClock()

    with (
        bounded_reads(clock.now + 5.0),
        pytest.raises(ReadNotYetVerified) as first,
    ):
        _ = index_present(index, clock=clock, sleep=clock.sleep)

    monkeypatch.setattr(verified_view, "_PROCESS", VerifiedView())
    clock.sleep(REPLACE_RETRY_SECONDS)
    with (
        bounded_reads(
            clock.now + 5.0,
            unverified_since=first.value.unverified_since,
            unverified_digest=first.value.digest,
        ),
        pytest.raises(ReadNotYetVerified) as second,
    ):
        _ = index_present(other, clock=clock, sleep=clock.sleep)

    assert second.value.digest != first.value.digest
    assert second.value.unverified_since > first.value.unverified_since

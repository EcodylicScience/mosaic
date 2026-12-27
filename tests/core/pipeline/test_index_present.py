"""A reader looks again for a tracked index before it takes it for absent.

A rename that replaces an index on a CIFS mount can leave its path absent for a
moment, so ``index_present`` waits for a tracked one and answers at once for one
that no record names.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from mosaic.core.pipeline.publish_temp import REPLACE_RETRY_SECONDS
from mosaic.core.pipeline.verified_view import display_reads, index_present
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

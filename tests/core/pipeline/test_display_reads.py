"""A read for display never waits for a record and never refuses.

A command that shows the dataset decides nothing that a later step relies on, and its
next read is newer, so it reads a file that matches no listed record as one plain read
at once. The mode is held per context, so a tool call that runs beside it keeps the
verified read. A read whose digest matches a listed record is read as it always is.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Final

import pandas as pd
import pytest

from mosaic.core.pipeline.generations import IndexGenerationStale
from mosaic.core.pipeline.index_commit import read_index_frame
from mosaic.core.pipeline.verified_view import (
    VerifiedView,
    display_reads,
    process_view,
)
from mosaic.core.pipeline.visibility import OS_VIEW, VISIBILITY_LIMIT_VARIABLE
from tests.helpers import (
    INDEX_NAME,
    Appending,
    SteppedClock,
    commit_over,
    index_text,
    record_numbers,
    replace_file,
)

LIMIT: Final = 30.0
START: Final = 1000.0


@pytest.fixture(autouse=True)
def a_limit_in_the_environment(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, str(LIMIT))
    yield


@pytest.fixture
def index(tmp_path: Path) -> Path:
    return tmp_path / INDEX_NAME


def commit_keys(root: Path, index: Path, *keys: str) -> bytes:
    _ = commit_over(OS_VIEW, root, index, Appending(*keys), SteppedClock())
    return index.read_bytes()


def keys_of(frame: pd.DataFrame) -> list[str]:
    return [str(key) for key in frame["key"]]


def test_a_display_read_of_an_index_changed_outside_the_fence_returns_the_file_at_once(
    tmp_path: Path, index: Path
) -> None:
    _ = commit_keys(tmp_path, index, "a")
    replace_file(index, index_text("a", "outside"))
    clock = SteppedClock(START)
    view = VerifiedView()

    with display_reads():
        frame = view.read(index, clock=clock, sleep=clock.sleep)

    assert keys_of(frame) == ["a", "outside"]
    assert clock.sleeps == []
    assert clock.now == START
    assert view.held_generation(index) is None


def test_the_same_read_outside_the_mode_refuses_after_the_wait(
    tmp_path: Path, index: Path
) -> None:
    _ = commit_keys(tmp_path, index, "a")
    replace_file(index, index_text("a", "outside"))
    clock = SteppedClock(START)

    with pytest.raises(IndexGenerationStale, match="--accept-current"):
        _ = VerifiedView().read(index, clock=clock, sleep=clock.sleep)

    assert clock.sleeps


def test_a_display_read_records_no_first_sight_for_a_later_verified_read(
    tmp_path: Path, index: Path
) -> None:
    _ = commit_keys(tmp_path, index, "a")
    replace_file(index, index_text("a", "outside"))
    clock = SteppedClock(START)
    view = VerifiedView()
    with display_reads():
        _ = view.read(index, clock=clock, sleep=clock.sleep)
    clock.sleep(LIMIT * 2)
    before = clock.now

    with pytest.raises(IndexGenerationStale):
        _ = view.read(index, clock=clock, sleep=clock.sleep)

    assert clock.now - before >= LIMIT


def test_a_display_read_prefers_the_unmatched_file_to_an_older_held_frame(
    tmp_path: Path, index: Path
) -> None:
    _ = commit_keys(tmp_path, index, "a")
    view = process_view()
    generation = record_numbers(tmp_path, index)[-1]
    _ = view.verify(index, generation=generation)
    replace_file(index, index_text("a", "outside"))
    clock = SteppedClock(START)

    with display_reads():
        shown = view.read(index, clock=clock, sleep=clock.sleep)
    verified = view.read(index, clock=clock, sleep=clock.sleep)

    assert keys_of(shown) == ["a", "outside"]
    assert keys_of(verified) == ["a"]
    assert view.held_generation(index) == generation
    assert clock.sleeps == []


def test_a_display_read_of_a_file_that_matches_a_record_reads_the_verified_frame(
    tmp_path: Path, index: Path
) -> None:
    _ = commit_keys(tmp_path, index, "a")
    older = commit_keys(tmp_path, index, "b")
    _ = commit_keys(tmp_path, index, "c")
    view = process_view()
    _ = view.verify(index, generation=record_numbers(tmp_path, index)[-1])
    replace_file(index, older)

    with display_reads():
        frame = view.read(index)

    assert keys_of(frame) == ["a", "b", "c"]


def test_the_mode_ends_with_its_block_and_nests(tmp_path: Path, index: Path) -> None:
    _ = commit_keys(tmp_path, index, "a")
    replace_file(index, index_text("a", "outside"))
    clock = SteppedClock(START)

    with display_reads():
        with display_reads():
            pass
        assert keys_of(VerifiedView().read(index, clock=clock)) == ["a", "outside"]
    with pytest.raises(IndexGenerationStale):
        _ = VerifiedView().read(index, clock=clock, sleep=clock.sleep)


def test_a_thread_beside_the_mode_keeps_the_verified_read(
    tmp_path: Path, index: Path
) -> None:
    _ = commit_keys(tmp_path, index, "a")
    replace_file(index, index_text("a", "outside"))
    refused: list[bool] = []

    def read_verified() -> None:
        clock = SteppedClock(START)
        try:
            _ = VerifiedView().read(index, clock=clock, sleep=clock.sleep)
        except IndexGenerationStale:
            refused.append(True)

    with display_reads():
        thread = threading.Thread(target=read_verified)
        thread.start()
        thread.join()

    assert refused == [True]


def test_the_plain_read_of_an_untracked_index_is_unchanged_by_the_mode(
    tmp_path: Path,
) -> None:
    untracked = tmp_path / "features" / "other" / "index.csv"
    replace_file(untracked, index_text("a"))

    with display_reads():
        frame = read_index_frame(untracked)

    assert keys_of(frame) == ["a"]

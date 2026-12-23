"""The verified view: a process reads no index older than the generation it verified.

A plain read of a replaced file can return an older version than one read before it,
because a stalled writer's late rename puts an older generation back. A process keeps
each frame it verified and reads that index through the view: a regressed file reads
as the verified frame, a newer record replaces the frame, an index no parent names is
read at the highest generation this host lists whose digest the file shows, and a file
that matches no listed record is waited for from the reader's own first sight of it.
"""

from __future__ import annotations

import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Final

import pandas as pd
import pytest

from mosaic.core.pipeline.generations import (
    IndexGenerationStale,
    content_digest,
    generation_directory,
    verified_index_read,
    verified_index_snapshot,
)
from mosaic.core.pipeline.index_commit import (
    ROWS_BATCH_VARIABLE,
    forget_pending,
    hold_pending,
    overlaid_index,
    read_index_frame,
)
from mosaic.core.pipeline.job import job_context
from mosaic.core.pipeline.verified_view import VerifiedView, process_view
from mosaic.core.pipeline.visibility import (
    OS_VIEW,
    VISIBILITY_LIMIT_VARIABLE,
    SharedView,
)
from tests.helpers import (
    INDEX_NAME,
    Appending,
    RecordingView,
    SimulatedShare,
    SteppedClock,
    age_records,
    commit_over,
    index_text,
    key_append,
    link_record,
    make_dataset,
    record_numbers,
    replace_file,
    written_unseen,
)

LIMIT: Final = 30.0
START: Final = 1000.0


@pytest.fixture(autouse=True)
def a_limit_in_the_environment(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, str(LIMIT))
    forget_pending()
    yield
    forget_pending()


@pytest.fixture
def index(tmp_path: Path) -> Path:
    return tmp_path / INDEX_NAME


def commit_keys(root: Path, index: Path, *keys: str) -> bytes:
    """Commit one generation that appends *keys*, and return the file it leaves."""
    _ = commit_over(OS_VIEW, root, index, Appending(*keys), SteppedClock())
    return index.read_bytes()


def keys_of(frame: pd.DataFrame) -> list[str]:
    return [str(key) for key in frame["key"]]


def newest(root: Path, index: Path) -> int:
    return record_numbers(root, index)[-1]


# --- A verified frame is read through ----------------------------------------------------


def test_a_regressed_file_after_a_verify_reads_the_verified_frame(
    tmp_path: Path, index: Path
) -> None:
    _ = commit_keys(tmp_path, index, "a")
    older = commit_keys(tmp_path, index, "b")
    _ = commit_keys(tmp_path, index, "c")
    view = process_view()
    verified = view.verify(index, generation=newest(tmp_path, index))
    replace_file(index, older)

    assert keys_of(verified) == ["a", "b", "c"]
    assert keys_of(read_index_frame(index)) == ["a", "b", "c"]
    assert keys_of(view.read(index)) == ["a", "b", "c"]
    assert index.read_bytes() == older


def test_a_regressed_file_reads_the_verified_frame_under_the_overlay(
    tmp_path: Path, index: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ROWS_BATCH_VARIABLE, "array-1")
    older = commit_keys(tmp_path, index, "a")
    _ = commit_keys(tmp_path, index, "b")
    _ = process_view().verify(index, generation=newest(tmp_path, index))
    replace_file(index, older)
    hold_pending(tmp_path, [key_append(INDEX_NAME, "z")])

    overlaid = overlaid_index(index)

    assert overlaid is not None
    assert keys_of(overlaid) == ["a", "b", "z"]


def test_a_read_with_no_held_record_leaves_the_overlay_to_the_plain_rule(
    tmp_path: Path, index: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ROWS_BATCH_VARIABLE, "array-1")
    _ = commit_keys(tmp_path, index, "a")

    assert overlaid_index(index) is None


def test_a_newer_record_replaces_the_frame_the_view_holds(
    tmp_path: Path, index: Path
) -> None:
    _ = commit_keys(tmp_path, index, "a")
    view = process_view()
    first = newest(tmp_path, index)
    _ = view.verify(index, generation=first)

    _ = commit_keys(tmp_path, index, "b")

    assert view.held_generation(index) == first
    assert keys_of(view.read(index)) == ["a", "b"]
    assert view.held_generation(index) == newest(tmp_path, index)
    assert keys_of(read_index_frame(index)) == ["a", "b"]


def test_a_verify_never_replaces_a_frame_with_an_older_generation(
    tmp_path: Path, index: Path
) -> None:
    _ = commit_keys(tmp_path, index, "a")
    first = newest(tmp_path, index)
    older = commit_keys(tmp_path, index, "b")
    _ = commit_keys(tmp_path, index, "c")
    view = process_view()
    held = newest(tmp_path, index)
    _ = view.verify(index, generation=held)
    replace_file(index, older)

    kept = view.verify(index, generation=first)

    assert keys_of(kept) == ["a", "b", "c"]
    assert view.held_generation(index) == held


def test_a_read_that_returns_a_frame_hands_out_a_copy(
    tmp_path: Path, index: Path
) -> None:
    _ = commit_keys(tmp_path, index, "a")
    view = process_view()
    _ = view.verify(index, generation=newest(tmp_path, index))

    handed = read_index_frame(index)
    handed.loc[0, "key"] = "changed"

    assert keys_of(read_index_frame(index)) == ["a"]


def test_an_untracked_index_reads_plainly_and_an_absent_one_reads_empty(
    tmp_path: Path, index: Path
) -> None:
    assert read_index_frame(index).empty
    replace_file(index, index_text("x"))

    assert keys_of(read_index_frame(index)) == ["x"]
    replace_file(index, index_text("x", "y"))
    assert keys_of(read_index_frame(index)) == ["x", "y"]


# --- An index no parent names ----------------------------------------------------------


def test_an_index_no_parent_names_is_read_at_its_highest_shown_generation(
    tmp_path: Path, index: Path
) -> None:
    _ = commit_keys(tmp_path, index, "a")
    shown = newest(tmp_path, index)
    link_record(
        tmp_path,
        index,
        shown + 1,
        base=content_digest(index.read_bytes()),
        digest=content_digest(index_text("a", "in-flight")),
    )
    clock = SteppedClock(START)
    view = VerifiedView()

    frame = view.read(index, clock=clock, sleep=clock.sleep)

    assert keys_of(frame) == ["a"]
    assert clock.sleeps == []
    assert view.held_generation(index) == shown


def test_an_index_no_parent_names_is_read_at_the_generation_a_regressed_file_shows(
    tmp_path: Path, index: Path
) -> None:
    _ = commit_keys(tmp_path, index, "a")
    older = commit_keys(tmp_path, index, "b")
    _ = commit_keys(tmp_path, index, "c")
    replace_file(index, older)
    clock = SteppedClock(START)
    view = VerifiedView()

    frame = view.read(index, clock=clock, sleep=clock.sleep)

    assert keys_of(frame) == ["a", "b"]
    assert clock.sleeps == []
    assert view.held_generation(index) == newest(tmp_path, index) - 1


# --- A file that matches no listed record ----------------------------------------------


def test_an_unmatched_file_waits_the_limit_from_first_sight_and_then_refuses(
    tmp_path: Path, index: Path
) -> None:
    _ = commit_keys(tmp_path, index, "a")
    replace_file(index, index_text("a", "outside"))
    clock = SteppedClock(START)
    view = VerifiedView()

    with pytest.raises(IndexGenerationStale, match="--accept-current"):
        _ = view.read(index, clock=clock, sleep=clock.sleep)

    assert clock.sleeps
    assert LIMIT <= clock.now - START <= LIMIT + 30.0
    assert view.held_generation(index) is None


def test_a_second_read_of_the_same_unmatched_file_does_not_wait_again(
    tmp_path: Path, index: Path
) -> None:
    _ = commit_keys(tmp_path, index, "a")
    replace_file(index, index_text("a", "outside"))
    clock = SteppedClock(START)
    view = VerifiedView()
    with pytest.raises(IndexGenerationStale):
        _ = view.read(index, clock=clock, sleep=clock.sleep)
    waited = len(clock.sleeps)

    with pytest.raises(IndexGenerationStale, match="--accept-current"):
        _ = view.read(index, clock=clock, sleep=clock.sleep)

    assert len(clock.sleeps) == waited


def test_the_wait_counts_from_the_readers_first_sight_not_the_age_of_the_records(
    tmp_path: Path, index: Path
) -> None:
    _ = commit_keys(tmp_path, index, "a")
    age_records(tmp_path, index, *record_numbers(tmp_path, index))
    replace_file(index, index_text("a", "outside"))
    clock = SteppedClock(START)

    with pytest.raises(IndexGenerationStale):
        _ = VerifiedView().read(index, clock=clock, sleep=clock.sleep)

    assert clock.now - START >= LIMIT


def test_an_index_idle_past_the_limit_is_read_once_its_record_shows(
    tmp_path: Path, index: Path
) -> None:
    before = commit_keys(tmp_path, index, "a")
    age_records(tmp_path, index, *record_numbers(tmp_path, index))
    after = index_text("a", "b")
    replace_file(index, after)
    clock = SteppedClock(START)
    number = newest(tmp_path, index) + 1

    def sleep(seconds: float) -> None:
        clock.sleep(seconds)
        if len(clock.sleeps) == 3:
            link_record(
                tmp_path,
                index,
                number,
                base=content_digest(before),
                digest=content_digest(after),
            )

    view = VerifiedView()
    frame = view.read(index, clock=clock, sleep=sleep)

    assert keys_of(frame) == ["a", "b"]
    assert len(clock.sleeps) == 3
    assert clock.now - START < LIMIT
    assert view.held_generation(index) == number


def test_an_unmatched_file_reads_the_frame_the_view_already_holds(
    tmp_path: Path, index: Path
) -> None:
    _ = commit_keys(tmp_path, index, "a")
    view = process_view()
    _ = view.verify(index, generation=newest(tmp_path, index))
    replace_file(index, index_text("a", "outside"))
    clock = SteppedClock(START)

    frame = view.read(index, clock=clock, sleep=clock.sleep)

    assert keys_of(frame) == ["a"]
    assert clock.sleeps == []


def test_a_read_of_the_verified_file_reads_the_file_and_lists_nothing(
    tmp_path: Path, index: Path
) -> None:
    _ = commit_keys(tmp_path, index, "a")
    view = VerifiedView()
    _ = view.verify(index, generation=newest(tmp_path, index))
    seen = RecordingView(OS_VIEW)

    frame = view.read(index, view=seen)

    assert keys_of(frame) == ["a"]
    assert seen.calls == [("read_bytes", index)]


def test_a_frame_held_of_a_dataset_that_was_made_again_is_not_read_for_the_new_one(
    tmp_path: Path, index: Path
) -> None:
    for key in ("a", "b", "c"):
        _ = commit_keys(tmp_path, index, key)
    view = process_view()
    _ = view.verify(index, generation=newest(tmp_path, index))
    shutil.rmtree(tmp_path / ".mosaic")
    index.unlink()
    _ = commit_keys(tmp_path, index, "x")

    assert keys_of(view.read(index)) == ["x"]
    assert view.held_generation(index) == newest(tmp_path, index)


def test_a_verify_of_an_index_under_no_tracked_dataset_is_refused(
    tmp_path: Path, index: Path
) -> None:
    replace_file(index, index_text("a"))

    with pytest.raises(ValueError, match="generation records"):
        _ = process_view().verify(index, generation=0)


def test_a_verify_waits_for_the_generation_it_is_given(
    tmp_path: Path, index: Path
) -> None:
    _ = commit_keys(tmp_path, index, "a")
    wanted = newest(tmp_path, index) + 1
    clock = SteppedClock(START)
    base = content_digest(index.read_bytes())
    after = index_text("a", "b")

    def sleep(seconds: float) -> None:
        clock.sleep(seconds)
        if len(clock.sleeps) == 2:
            link_record(
                tmp_path, index, wanted, base=base, digest=content_digest(after)
            )
            replace_file(index, after)

    view = VerifiedView()
    frame = view.verify(index, generation=wanted, clock=clock, sleep=sleep)

    assert keys_of(frame) == ["a", "b"]
    assert view.held_generation(index) == wanted
    assert keys_of(verified_index_read(OS_VIEW, tmp_path, index)) == ["a", "b"]


class LaggingListing(RecordingView):
    """A view whose listing of *directory* leaves out *names*, which still stat.

    A path in :attr:`invisible` neither lists nor stats, as a record does that this
    host looked up before it was written.
    """

    def __init__(self, inner: SharedView, directory: Path, *names: str) -> None:
        super().__init__(inner)
        self.directory = directory
        self.unlisted = frozenset(names)

    def list_directory(self, path: Path) -> tuple[str, ...]:
        listed = super().list_directory(path)
        if path != self.directory:
            return listed
        return tuple(name for name in listed if name not in self.unlisted)


def test_a_listing_behind_the_held_generation_keeps_the_frame(
    tmp_path: Path, index: Path
) -> None:
    older = commit_keys(tmp_path, index, "a")
    _ = commit_keys(tmp_path, index, "b")
    _ = commit_keys(tmp_path, index, "c")
    held = newest(tmp_path, index)
    view = process_view()
    _ = view.verify(index, generation=held)
    replace_file(index, older)
    directory = generation_directory(tmp_path, index)
    lagging = LaggingListing(OS_VIEW, directory, f"{held}.json")
    lagging.invisible.add(directory / f"{held - 1}.json")

    frame = view.read(index, view=lagging)

    assert keys_of(frame) == ["a", "b", "c"]
    assert view.held_generation(index) == held


def test_a_held_frame_whose_record_is_gone_is_forgotten(
    tmp_path: Path, index: Path
) -> None:
    for key in ("a", "b", "c"):
        _ = commit_keys(tmp_path, index, key)
    view = process_view()
    _ = view.verify(index, generation=newest(tmp_path, index))
    shutil.rmtree(generation_directory(tmp_path, index))
    index.unlink()
    _ = commit_keys(tmp_path, index, "x")
    assert newest(tmp_path, index) < 3

    assert keys_of(view.read(index)) == ["x"]
    assert view.held_generation(index) == newest(tmp_path, index)


# --- A record that the mount hides until its directory changes ------------------------


def a_hidden_newest_record(root: Path, index: Path) -> RecordingView:
    """Commit two generations, and return a view that misses the newer record."""
    index.parent.mkdir(parents=True, exist_ok=True)
    _ = commit_keys(root, index, "a")
    _ = commit_keys(root, index, "b")
    share = SimulatedShare(root)
    host = share.host("reader")
    host.faults.hidden_until_changed = True
    record = generation_directory(root, index) / f"{newest(root, index)}.json"
    written_unseen(share, record)
    return RecordingView(host)


def test_a_read_inside_an_attempt_finds_a_hidden_generation_record(
    tmp_path: Path,
) -> None:
    ds = make_dataset(tmp_path / "ds")
    index = ds.base_dir / INDEX_NAME
    view = a_hidden_newest_record(ds.base_dir, index)
    clock = SteppedClock()

    with job_context(ds, kind="feature", target="speed"):
        frame = VerifiedView().read(index, view=view, clock=clock, sleep=clock.sleep)

    assert keys_of(frame) == ["a", "b"]
    assert clock.now < LIMIT


def test_an_attempt_changes_nothing_in_a_linked_dataset(tmp_path: Path) -> None:
    ds = make_dataset(tmp_path / "ds")
    linked = make_dataset(tmp_path / "linked")
    index = linked.base_dir / INDEX_NAME
    view = a_hidden_newest_record(linked.base_dir, index)
    clock = SteppedClock()

    with (
        job_context(ds, kind="feature", target="speed"),
        pytest.raises(IndexGenerationStale),
    ):
        _ = VerifiedView().read(index, view=view, clock=clock, sleep=clock.sleep)

    assert view.count("change_directory") == 0


def test_a_snapshot_read_outside_a_writer_changes_no_directory(tmp_path: Path) -> None:
    index = tmp_path / INDEX_NAME
    view = a_hidden_newest_record(tmp_path, index)
    clock = SteppedClock()

    with pytest.raises(IndexGenerationStale):
        _ = verified_index_snapshot(
            view, tmp_path, index, clock=clock, sleep=clock.sleep
        )

    assert view.count("change_directory") == 0

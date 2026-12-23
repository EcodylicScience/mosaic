"""``commit_generation``: the fence that numbers every rewrite of an index.

The cases cover the record's place, name and content, the first commit to an
untracked index, the wait while the file matches no record, the retry after a
lost link (backoff, the highest number seen, the writer's own token, a build run
again on the newer base, no lock held while it sleeps), the re-observation of an
old look, and the refusal of a mount without hard links.
"""

from __future__ import annotations

import errno
import hashlib
import os
import re
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path

import pandas as pd
import pytest

from mosaic.core.entry import to_safe_name
from mosaic.core.pipeline.generations import (
    GenerationBuild,
    GenerationRecord,
    IndexFenceUnsupported,
    NO_SIDECAR_RULES,
    IndexGenerationStale,
    AppliedRange,
    boot_seconds,
    commit_generation,
    content_digest,
    generation_directory,
    is_tracked,
    parse_generation_record,
)
from mosaic.core.pipeline import index_commit
from mosaic.core.pipeline.index_commit import IndexBuild, write_index_file
from mosaic.core.pipeline.index_lock import index_lock_held_by_this_thread
from mosaic.core.pipeline.row_families import PendingFinish
from mosaic.core.pipeline.visibility import (
    VISIBILITY_LIMIT_VARIABLE,
    FileStat,
    OS_VIEW,
    OsView,
    SharedView,
    visibility_limit,
)
from tests.helpers import (
    INDEX_NAME,
    WRITER,
    Appending,
    HostFaults,
    RecordingView,
    SimulatedShare,
    SteppedClock,
    commit_over,
    frame_of,
    index_text,
    key_append,
    link_record,
    record_numbers,
    records_of,
    replace_file,
    written_unseen,
)


@pytest.fixture(autouse=True)
def _no_limit_in_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(VISIBILITY_LIMIT_VARIABLE, raising=False)


@pytest.fixture
def index(tmp_path: Path) -> Path:
    return tmp_path / INDEX_NAME


class SpyView:
    """A view that records every call and can hide names or run a hook before a link."""

    def __init__(self, inner: SharedView) -> None:
        self.inner = inner
        self.calls: list[tuple[str, Path]] = []
        self.hidden: set[str] = set()
        self.unlisted: set[str] = set()
        self.before_link: Callable[[Path], None] | None = None
        self.before_rename: Callable[[Path], None] | None = None
        self.on_refresh: Callable[[Path], None] | None = None
        self.refuse_link: OSError | None = None

    def _check(self, path: Path) -> None:
        if path.name in self.hidden:
            raise FileNotFoundError(errno.ENOENT, "hidden", str(path))

    def read_bytes(self, path: Path) -> bytes:
        self.calls.append(("read_bytes", path))
        self._check(path)
        return self.inner.read_bytes(path)

    def list_directory(self, path: Path) -> tuple[str, ...]:
        self.calls.append(("list_directory", path))
        return tuple(
            name
            for name in self.inner.list_directory(path)
            if name not in self.hidden and name not in self.unlisted
        )

    def stat(self, path: Path) -> FileStat:
        self.calls.append(("stat", path))
        self._check(path)
        return self.inner.stat(path)

    def link(self, source: Path, target: Path) -> None:
        self.calls.append(("link", target))
        if self.before_link is not None:
            self.before_link(target)
        if self.refuse_link is not None:
            raise self.refuse_link
        self.inner.link(source, target)

    def rename(self, source: Path, target: Path) -> None:
        self.calls.append(("rename", target))
        if self.before_rename is not None:
            self.before_rename(target)
        self.inner.rename(source, target)

    def unlink(self, path: Path) -> None:
        self.calls.append(("unlink", path))
        self.inner.unlink(path)

    def fsync_directory(self, path: Path) -> None:
        self.calls.append(("fsync_directory", path))
        self.inner.fsync_directory(path)

    def refresh_directory(self, path: Path) -> None:
        self.calls.append(("refresh_directory", path))
        if self.on_refresh is not None:
            self.on_refresh(path)
        self.inner.refresh_directory(path)

    def change_directory(self, path: Path) -> None:
        self.calls.append(("change_directory", path))
        self.inner.change_directory(path)

    def links(self) -> list[str]:
        return [path.name for call, path in self.calls if call == "link"]


# --- Place, name and content ---------------------------------------------------


def test_a_record_lives_under_the_index_generations_of_the_dataset_by_its_encoded_path(
    tmp_path: Path, index: Path
) -> None:
    directory = generation_directory(tmp_path, index)

    assert directory == (
        tmp_path / ".mosaic" / "index-generations" / to_safe_name(INDEX_NAME)
    )
    assert directory.name == "features%2Fspeed%2Findex.csv"


def test_a_key_past_one_path_component_is_abbreviated_by_digest(
    tmp_path: Path,
) -> None:
    long_index = tmp_path / "features" / ("speed+" * 60 + "end") / "index.csv"
    other = tmp_path / "features" / ("speed+" * 60 + "other") / "index.csv"

    directory = generation_directory(tmp_path, long_index)

    assert len(directory.name.encode("utf-8")) <= 255
    assert "~" in directory.name
    assert directory.parent == tmp_path / ".mosaic" / "index-generations"
    assert generation_directory(tmp_path, other) != directory


def test_an_index_outside_the_dataset_has_no_generation_directory(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="outside"):
        _ = generation_directory(tmp_path / "dataset", tmp_path / "elsewhere" / "i.csv")


def test_the_first_commit_creates_record_zero_from_the_digest_of_the_file_and_then_generation_one(
    tmp_path: Path, index: Path
) -> None:
    clock = SteppedClock()
    build = Appending("a", applied=(AppliedRange("rows/b/e.p.jsonl", 1, 4),))

    value = commit_over(OsView(), tmp_path, index, build, clock)

    empty = "sha256:" + hashlib.sha256(b"").hexdigest()
    result = index_text("a")
    zero, one = records_of(tmp_path, index)
    assert value == 1
    assert zero["generation"] == 0
    assert zero["index"] == INDEX_NAME
    assert zero["base"] == zero["digest"] == empty
    assert zero["size"] == 0
    assert zero["applied"] == []
    assert zero["sidecars"] == {}
    assert one["generation"] == 1
    assert one["base"] == empty
    assert one["digest"] == "sha256:" + hashlib.sha256(result).hexdigest()
    assert one["size"] == len(result)
    assert one["applied"] == [{"file": "rows/b/e.p.jsonl", "from": 1, "to": 4}]
    assert index.read_bytes() == result
    assert clock.sleeps == []


def test_record_zero_of_an_existing_file_holds_the_digest_of_that_file(
    tmp_path: Path, index: Path
) -> None:
    existing = index_text("x", "y")
    replace_file(index, existing)

    _ = commit_over(OsView(), tmp_path, index, Appending("z"), SteppedClock())

    zero, one = records_of(tmp_path, index)
    assert zero["base"] == zero["digest"] == content_digest(existing)
    assert zero["size"] == len(existing)
    assert one["base"] == content_digest(existing)
    assert index.read_bytes() == index_text("x", "y", "z")


def test_a_record_names_its_writer_with_a_token_of_this_write_and_the_time(
    tmp_path: Path, index: Path
) -> None:
    finishes = (PendingFinish("run-1", (("g", "s"),), "2026-12-10T14:03:11Z"),)

    def build(base: pd.DataFrame) -> GenerationBuild[None]:
        frame = pd.concat([base, frame_of("a")], ignore_index=True)
        return GenerationBuild(frame, None, pending_finishes=finishes)

    _ = commit_over(OsView(), tmp_path, index, build, SteppedClock())
    _ = commit_over(OsView(), tmp_path, index, Appending("b"), SteppedClock())

    _, one, two = records_of(tmp_path, index)
    writer = one["writer"]
    assert isinstance(writer, dict)
    assert writer["execution_id"] == "01EXECUTION"
    assert writer["process"] == "01PROCESS"
    assert isinstance(writer["token"], str) and len(writer["token"]) >= 16
    assert two["writer"] != writer
    assert one["pending_finishes"] == [
        {"run_id": "run-1", "entries": [["g", "s"]], "at": "2026-12-10T14:03:11Z"}
    ]
    at = one["at"]
    assert isinstance(at, str) and at.endswith("Z") and "T" in at


def test_build_is_handed_the_base_and_each_commit_builds_over_the_one_before(
    tmp_path: Path, index: Path
) -> None:
    first, second = Appending("a"), Appending("b")

    _ = commit_over(OsView(), tmp_path, index, first, SteppedClock())
    _ = commit_over(OsView(), tmp_path, index, second, SteppedClock())

    assert first.bases[0].empty
    assert second.bases[0]["key"].tolist() == ["a"]
    assert index.read_bytes() == index_text("a", "b")
    assert [record["generation"] for record in records_of(tmp_path, index)] == [0, 1, 2]


def test_a_build_with_no_frame_writes_no_record_and_no_file(
    tmp_path: Path, index: Path
) -> None:
    def build(base: pd.DataFrame) -> GenerationBuild[str]:
        return GenerationBuild(None, "nothing")

    assert commit_over(OsView(), tmp_path, index, build, SteppedClock()) == "nothing"

    assert records_of(tmp_path, index) == []
    assert not index.exists()


def test_sidecars_are_written_after_the_link_and_before_the_rename_with_their_digests_in_the_record(
    tmp_path: Path, index: Path
) -> None:
    sidecar = "features/speed/run-1/params.json"
    (tmp_path / sidecar).parent.mkdir(parents=True)

    def build(base: pd.DataFrame) -> GenerationBuild[None]:
        frame = pd.concat([base, frame_of("a")], ignore_index=True)
        return GenerationBuild(frame, None, sidecars={sidecar: b'{"a": 1}'})

    spy = SpyView(OsView())
    at_link: list[bool] = []
    at_rename: list[bool] = []
    spy.before_link = lambda target: at_link.append((tmp_path / sidecar).exists())
    spy.before_rename = lambda target: (
        at_rename.append((tmp_path / sidecar).exists()) if target == index else None
    )

    _ = commit_over(spy, tmp_path, index, build, SteppedClock())

    _, one = records_of(tmp_path, index)
    assert one["sidecars"] == {sidecar: content_digest(b'{"a": 1}')}
    assert (tmp_path / sidecar).read_bytes() == b'{"a": 1}'
    assert at_link == [False, False]
    assert at_rename == [True]


def test_the_directory_is_synced_right_after_the_rename_over_the_index(
    tmp_path: Path, index: Path
) -> None:
    spy = SpyView(OsView())

    _ = commit_over(spy, tmp_path, index, Appending("a"), SteppedClock())

    position = spy.calls.index(("rename", index))
    assert spy.calls[position + 1] == ("fsync_directory", index.parent)


def test_a_commit_leaves_no_temporary_file_in_either_directory(
    tmp_path: Path, index: Path
) -> None:
    _ = commit_over(OsView(), tmp_path, index, Appending("a"), SteppedClock())

    leftovers = [
        path
        for directory in (index.parent, generation_directory(tmp_path, index))
        for path in directory.iterdir()
        if path.name.endswith(".tmp")
    ]
    assert leftovers == []


def test_write_index_file_on_a_tracked_index_is_one_generation_over_the_verified_base(
    tmp_path: Path, index: Path
) -> None:
    _ = commit_over(OsView(), tmp_path, index, Appending("a"), SteppedClock())

    def build(base: pd.DataFrame) -> IndexBuild[list[str]]:
        frame = pd.concat([base, frame_of("b")], ignore_index=True)
        return IndexBuild(frame, base["key"].tolist())

    seen = write_index_file(index, build, dataset_dir=tmp_path)

    assert seen == ["a"]
    assert index.read_bytes() == index_text("a", "b")
    records = records_of(tmp_path, index)
    assert [record["generation"] for record in records] == [0, 1, 2]
    assert records[2]["base"] == records[1]["digest"]


def _tracking_write(index: Path, key: str, tmp_path: Path) -> None:
    def build(base: pd.DataFrame) -> IndexBuild[None]:
        return IndexBuild(pd.concat([base, frame_of(key)], ignore_index=True), None)

    write_index_file(index, build, dataset_dir=tmp_path)


def test_a_writer_decides_again_inside_the_lock_when_the_index_became_tracked_before_it(
    tmp_path: Path, index: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = index_commit.index_lock
    fired: list[bool] = []

    @contextmanager
    def lock_after_another_commit(path: Path) -> Generator[None]:
        if not fired:
            fired.append(True)
            _ = commit_over(OsView(), tmp_path, index, Appending("c"), SteppedClock())
        with real(path):
            yield

    monkeypatch.setattr(index_commit, "index_lock", lock_after_another_commit)

    _tracking_write(index, "w", tmp_path)

    assert fired == [True]
    records = records_of(tmp_path, index)
    assert [record["generation"] for record in records] == [0, 1, 2]
    assert records[2]["base"] == records[1]["digest"]
    assert index.read_bytes() == index_text("c", "w")


def test_a_write_refreshes_the_generation_directory_before_it_decides_whether_the_index_is_tracked(
    tmp_path: Path, index: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spy = SpyView(OsView())
    monkeypatch.setattr(index_commit, "OS_VIEW", spy)

    _tracking_write(index, "w", tmp_path)

    directory = generation_directory(tmp_path, index)
    calls = [call for call in spy.calls if call[1] == directory]
    assert calls[0] == ("refresh_directory", directory)
    assert ("list_directory", directory) in calls


def test_two_direct_writes_of_one_process_name_the_same_ulid_as_their_process(
    tmp_path: Path, index: Path
) -> None:
    _ = commit_over(OsView(), tmp_path, index, Appending("a"), SteppedClock())

    _tracking_write(index, "b", tmp_path)
    _tracking_write(index, "c", tmp_path)

    directory = generation_directory(tmp_path, index)
    parsed = [
        parse_generation_record((directory / f"{number}.json").read_bytes())
        for number in (2, 3)
    ]
    written = [record for record in parsed if record is not None]
    assert len(written) == 2
    assert written[0].writer.process == written[1].writer.process
    assert re.fullmatch(r"[0-9A-HJKMNP-TV-Z]{26}", written[0].writer.process)
    assert {record.writer.execution_id for record in written} == {""}


@pytest.mark.skipif(not hasattr(os, "fork"), reason="the platform cannot fork")
def test_a_forked_child_names_itself_apart_from_its_parent() -> None:
    parent = index_commit.direct_writer().process
    read_end, write_end = os.pipe()
    child = os.fork()
    if child == 0:
        status = 1
        try:
            os.close(read_end)
            with os.fdopen(write_end, "w", encoding="utf-8") as pipe:
                _ = pipe.write(index_commit.direct_writer().process)
            status = 0
        finally:
            os._exit(status)
    os.close(write_end)
    with os.fdopen(read_end, encoding="utf-8") as pipe:
        reported = pipe.read()
    _ = os.waitpid(child, 0)

    assert re.fullmatch(r"[0-9A-HJKMNP-TV-Z]{26}", reported)
    assert reported != parent
    assert index_commit.direct_writer().process == parent


@pytest.mark.skipif(not hasattr(os, "fork"), reason="the platform cannot fork")
def test_a_forked_child_writes_its_own_rows_file_apart_from_its_parent(
    tmp_path: Path,
) -> None:
    index_commit.end_direct_files()
    parent = index_commit.record_direct(tmp_path, [key_append(INDEX_NAME, "a")])
    read_end, write_end = os.pipe()
    child = os.fork()
    if child == 0:
        status = 1
        try:
            os.close(read_end)
            with os.fdopen(write_end, "w", encoding="utf-8") as pipe:
                written = index_commit.record_direct(
                    tmp_path, [key_append(INDEX_NAME, "b")]
                )
                _ = pipe.write(written.file)
            status = 0
        finally:
            os._exit(status)
    os.close(write_end)
    with os.fdopen(read_end, encoding="utf-8") as pipe:
        reported = pipe.read()
    _ = os.waitpid(child, 0)
    index_commit.end_direct_files()

    assert reported.startswith(".mosaic/rows/direct/")
    assert reported != parent.file


def test_the_boot_clock_does_not_run_backwards() -> None:
    first = boot_seconds()
    time.sleep(0.01)

    assert boot_seconds() > first


def test_write_index_file_on_an_untracked_index_writes_no_record(
    tmp_path: Path, index: Path
) -> None:
    def build(base: pd.DataFrame) -> IndexBuild[None]:
        return IndexBuild(pd.concat([base, frame_of("b")], ignore_index=True), None)

    write_index_file(index, build, dataset_dir=tmp_path)

    assert index.read_bytes() == index_text("b")
    assert records_of(tmp_path, index) == []


def test_a_record_reads_back_as_written_and_a_cut_or_foreign_file_reads_as_none() -> (
    None
):
    record = GenerationRecord(
        generation=3,
        index=INDEX_NAME,
        base="sha256:a",
        digest="sha256:b",
        size=7,
        writer=WRITER,
        token="t" * 32,
        applied=(AppliedRange("rows/b/e.p.jsonl", 2, 5),),
        sidecars={"f/params.json": "sha256:c"},
        pending_finishes=(
            PendingFinish("r", (("g", "s"),), "2026-12-10T14:03:11Z"),
            PendingFinish("q", None, "2026-12-10T14:03:12Z"),
        ),
        at="2026-12-10T14:03:11Z",
    )

    assert parse_generation_record(record.to_json()) == record
    whole = record.to_json()
    for damaged in (b"", whole[:20], b"[]", b'{"generation": 1}', b"\x00" * 40):
        assert parse_generation_record(damaged) is None


def test_an_index_is_tracked_once_its_directory_lists_a_record(
    tmp_path: Path, index: Path
) -> None:
    assert not is_tracked(OsView(), tmp_path, index)
    generation_directory(tmp_path, index).mkdir(parents=True)
    assert not is_tracked(OsView(), tmp_path, index)

    _ = commit_over(OsView(), tmp_path, index, Appending("a"), SteppedClock())

    assert is_tracked(OsView(), tmp_path, index)


# --- Observe ---------------------------------------------------------------------


def test_a_record_the_listing_misses_is_found_by_name_without_waiting(
    tmp_path: Path, index: Path
) -> None:
    _ = commit_over(OsView(), tmp_path, index, Appending("a"), SteppedClock())
    spy = SpyView(OsView())
    spy.unlisted = {"1.json"}
    clock = SteppedClock()
    build = Appending("b")

    _ = commit_over(spy, tmp_path, index, build, clock)

    assert clock.sleeps == []
    assert [base["key"].tolist() for base in build.bases] == [["a"]]
    assert [record["generation"] for record in records_of(tmp_path, index)] == [0, 1, 2]


def test_a_file_that_matches_no_record_is_waited_on_with_backoff_and_then_refused(
    tmp_path: Path, index: Path
) -> None:
    _ = commit_over(OsView(), tmp_path, index, Appending("a"), SteppedClock())
    replace_file(index, index_text("written", "elsewhere"))
    clock = SteppedClock()
    build = Appending("b")

    with visibility_limit(30), pytest.raises(IndexGenerationStale) as raised:
        _ = commit_over(OsView(), tmp_path, index, build, clock)

    message = str(raised.value)
    assert str(index) in message
    assert content_digest(index_text("written", "elsewhere")) in message
    assert "1" in message
    # The directory change at half the limit starts the backoff over.
    assert clock.sleeps[:5] == [1.0, 2.0, 4.0, 8.0, 1.0]
    assert sum(clock.sleeps) == 30.0
    assert build.bases == []
    assert index.read_bytes() == index_text("written", "elsewhere")
    assert len(records_of(tmp_path, index)) == 2


def test_the_wait_counts_from_the_first_look_and_restarts_when_a_newer_record_appears(
    tmp_path: Path, index: Path
) -> None:
    _ = commit_over(OsView(), tmp_path, index, Appending("a"), SteppedClock())
    latest = content_digest(index_text("a"))
    replace_file(index, index_text("foreign"))
    clock = SteppedClock()
    appeared: list[float] = []

    def sleep(seconds: float) -> None:
        clock.sleep(seconds)
        if len(clock.sleeps) == 3:
            link_record(
                tmp_path, index, 2, base=latest, digest=content_digest(b"other")
            )
            appeared.append(clock.now)

    with visibility_limit(20), pytest.raises(IndexGenerationStale):
        _ = commit_generation(
            OsView(),
            tmp_path,
            index,
            Appending("b"),
            WRITER,
            rules=NO_SIDECAR_RULES,
            clock=clock,
            sleep=sleep,
        )

    assert appeared == [7.0]
    assert clock.now == pytest.approx(7.0 + 20.0)


def test_a_write_waits_for_the_file_to_reach_the_latest_record_and_then_builds(
    tmp_path: Path, index: Path
) -> None:
    _ = commit_over(OsView(), tmp_path, index, Appending("a"), SteppedClock())
    old = index.read_bytes()
    replace_file(index, index_text("stale"))
    clock = SteppedClock()

    def sleep(seconds: float) -> None:
        clock.sleep(seconds)
        replace_file(index, old)

    build = Appending("b")
    _ = commit_generation(
        OsView(),
        tmp_path,
        index,
        build,
        WRITER,
        rules=NO_SIDECAR_RULES,
        clock=clock,
        sleep=sleep,
    )

    assert clock.sleeps == [1.0]
    assert len(build.bases) == 1
    assert build.bases[0]["key"].tolist() == ["a"]


# --- Fence -------------------------------------------------------------------------


def test_a_lost_link_backs_off_builds_again_on_the_newer_base_and_keeps_the_winners_record(
    tmp_path: Path, index: Path
) -> None:
    _ = commit_over(OsView(), tmp_path, index, Appending("a"), SteppedClock())
    clock = SteppedClock()
    spy = SpyView(OsView())
    build = Appending("b")
    taken = index_text("a", "x")

    def other_takes_the_number(target: Path) -> None:
        if target.name == "2.json" and not (target.parent / "2.json").exists():
            link_record(
                tmp_path,
                index,
                2,
                base=content_digest(index_text("a")),
                digest=content_digest(taken),
            )
            replace_file(index, taken)

    spy.before_link = other_takes_the_number

    _ = commit_over(spy, tmp_path, index, build, clock)

    assert spy.links() == ["2.json", "3.json"]
    assert clock.sleeps == [1.0]
    assert [base["key"].tolist() for base in build.bases] == [["a"], ["a", "x"]]
    records = records_of(tmp_path, index)
    assert [record["generation"] for record in records] == [0, 1, 2, 3]
    other = records[2]["writer"]
    assert isinstance(other, dict)
    assert other["token"] == "another-token"
    assert records[3]["base"] == content_digest(taken)
    assert index.read_bytes() == index_text("a", "x", "b")
    leftovers = [
        path.name
        for path in generation_directory(tmp_path, index).iterdir()
        if path.name.endswith(".tmp")
    ]
    assert leftovers == []


def test_the_highest_number_seen_is_carried_past_a_listing_and_lookup_that_hide_it(
    tmp_path: Path, index: Path
) -> None:
    _ = commit_over(OsView(), tmp_path, index, Appending("a"), SteppedClock())
    clock = SteppedClock()
    spy = SpyView(OsView())
    build = Appending("b")
    taken = index_text("a", "x")
    directory = generation_directory(tmp_path, index)
    armed = False
    looks_hidden = 0

    def other_takes_the_number(target: Path) -> None:
        nonlocal armed
        if target.name == "2.json" and not (directory / "2.json").exists():
            link_record(
                tmp_path,
                index,
                2,
                base=content_digest(index_text("a")),
                digest=content_digest(taken),
            )
            armed = True

    def on_refresh(path: Path) -> None:
        nonlocal looks_hidden
        if path != directory or not armed:
            return
        looks_hidden += 1
        if looks_hidden == 1:
            spy.hidden.add("2.json")
        elif looks_hidden == 5:
            spy.hidden.discard("2.json")
            replace_file(index, taken)

    spy.before_link = other_takes_the_number
    spy.on_refresh = on_refresh

    _ = commit_over(spy, tmp_path, index, build, clock)

    assert spy.links() == ["2.json", "3.json"]
    assert [base["key"].tolist() for base in build.bases] == [["a"], ["a", "x"]]
    assert index.read_bytes() == index_text("a", "x", "b")


def test_a_lost_link_to_record_zero_builds_again_over_the_tracked_index(
    tmp_path: Path, index: Path
) -> None:
    spy = SpyView(OsView())
    build = Appending("a")
    empty = content_digest(b"")

    def other_creates_record_zero(target: Path) -> None:
        if target.name == "0.json" and not (target.parent / "0.json").exists():
            link_record(tmp_path, index, 0, base=empty, digest=empty)

    spy.before_link = other_creates_record_zero
    clock = SteppedClock()

    _ = commit_over(spy, tmp_path, index, build, clock)

    assert spy.links() == ["0.json", "1.json"]
    assert len(build.bases) == 2
    assert clock.sleeps == [1.0]
    records = records_of(tmp_path, index)
    assert [record["generation"] for record in records] == [0, 1]
    zero = records[0]["writer"]
    assert isinstance(zero, dict)
    assert zero["token"] == "another-token"
    assert records[1]["base"] == empty
    assert index.read_bytes() == index_text("a")


def test_a_link_that_succeeded_and_reported_exists_is_the_writers_own_win(
    tmp_path: Path, index: Path
) -> None:
    share = SimulatedShare(tmp_path)
    host = share.host("a")
    host.faults = HostFaults(link_reports_exists=1)
    clock = SteppedClock()
    build = Appending("a")

    _ = commit_over(host, tmp_path, index, build, clock)

    assert len(build.bases) == 1
    assert [record["generation"] for record in records_of(tmp_path, index)] == [0, 1]
    assert index.read_bytes() == index_text("a")
    assert clock.sleeps == []


def test_a_record_read_after_exists_that_is_absent_empty_or_cut_short_is_read_again_with_backoff(
    tmp_path: Path, index: Path
) -> None:
    _ = commit_over(OsView(), tmp_path, index, Appending("a"), SteppedClock())
    share = SimulatedShare(tmp_path)
    host = share.host("a")
    host.faults = HostFaults(
        link_reports_exists=1, read_after_exists=("enoent", "empty", "unparsable")
    )
    clock = SteppedClock()
    build = Appending("b")

    _ = commit_over(host, tmp_path, index, build, clock)

    assert len(build.bases) == 1
    assert clock.sleeps == [1.0, 2.0, 4.0]
    assert [record["generation"] for record in records_of(tmp_path, index)] == [0, 1, 2]
    assert index.read_bytes() == index_text("a", "b")


def test_a_lost_link_restarts_the_wait_for_the_record_it_found_taken(
    tmp_path: Path, index: Path
) -> None:
    _ = commit_over(OsView(), tmp_path, index, Appending("a"), SteppedClock())
    replace_file(index, index_text("foreign"))
    share = SimulatedShare(tmp_path)
    host = share.host("a")
    host.faults = HostFaults(link_reports_exists=1, read_after_exists=("unparsable",))
    clock = SteppedClock()
    view = RecordingView(host)
    refreshes: list[Path] = []

    def pass_the_limit(operation: str, path: Path) -> None:
        if operation == "refresh_directory" and path == index.parent:
            refreshes.append(path)
            if len(refreshes) == 2:
                replace_file(index, index_text("a"))
        if operation == "link" and path.name == "2.json":
            clock.sleep(25.0)

    view.hook = pass_the_limit

    with visibility_limit(20):
        _ = commit_over(view, tmp_path, index, Appending("b"), clock)

    assert [record["generation"] for record in records_of(tmp_path, index)] == [0, 1, 2]
    assert index.read_bytes() == index_text("a", "b")


def test_a_record_that_never_reads_is_refused_past_the_limit(
    tmp_path: Path, index: Path
) -> None:
    _ = commit_over(OsView(), tmp_path, index, Appending("a"), SteppedClock())
    spy = SpyView(OsView())
    clock = SteppedClock()

    def hidden_winner(target: Path) -> None:
        if target.name == "2.json" and not (target.parent / "2.json").exists():
            link_record(tmp_path, index, 2, base="x", digest="y")
            spy.hidden.add("2.json")

    spy.before_link = hidden_winner

    with visibility_limit(20), pytest.raises(IndexGenerationStale, match=r"2\.json"):
        _ = commit_over(spy, tmp_path, index, Appending("b"), clock)

    assert spy.links() == ["2.json"]
    assert clock.now == pytest.approx(20.0)


def test_index_lock_is_not_held_while_the_writer_sleeps(
    tmp_path: Path, index: Path
) -> None:
    _ = commit_over(OsView(), tmp_path, index, Appending("a"), SteppedClock())
    held_during_sleep: list[bool] = []
    clock = SteppedClock()
    spy = SpyView(OsView())
    taken = index_text("a", "x")

    def other_takes_the_number(target: Path) -> None:
        if target.name == "2.json" and not (target.parent / "2.json").exists():
            link_record(
                tmp_path,
                index,
                2,
                base=content_digest(index_text("a")),
                digest=content_digest(taken),
            )

    spy.before_link = other_takes_the_number

    def sleep(seconds: float) -> None:
        held_during_sleep.append(index_lock_held_by_this_thread(index))
        clock.sleep(seconds)
        if len(clock.sleeps) == 2:
            replace_file(index, taken)

    _ = commit_generation(
        spy,
        tmp_path,
        index,
        Appending("b"),
        WRITER,
        rules=NO_SIDECAR_RULES,
        clock=clock,
        sleep=sleep,
    )

    assert len(held_during_sleep) >= 2
    assert held_during_sleep == [False] * len(held_during_sleep)


def test_index_lock_is_held_from_the_look_to_the_publish(
    tmp_path: Path, index: Path
) -> None:
    held: list[bool] = []

    def build(base: pd.DataFrame) -> GenerationBuild[None]:
        held.append(index_lock_held_by_this_thread(index))
        return GenerationBuild(
            pd.concat([base, frame_of("a")], ignore_index=True), None
        )

    spy = SpyView(OsView())
    spy.before_link = lambda target: held.append(index_lock_held_by_this_thread(index))

    _ = commit_over(spy, tmp_path, index, build, SteppedClock())

    assert held == [True, True, True]
    assert not index_lock_held_by_this_thread(index)


@pytest.mark.parametrize("code", [errno.EPERM, errno.EOPNOTSUPP])
def test_a_mount_that_refuses_hard_links_is_unsupported_and_leaves_nothing_behind(
    tmp_path: Path, index: Path, code: int
) -> None:
    spy = SpyView(OsView())
    spy.refuse_link = OSError(code, os.strerror(code))

    with pytest.raises(IndexFenceUnsupported) as raised:
        _ = commit_over(spy, tmp_path, index, Appending("a"), SteppedClock())

    message = str(raised.value)
    assert str(tmp_path.resolve()) in message
    assert "hard link" in message
    assert records_of(tmp_path, index) == []
    assert [
        path.name for path in index.parent.iterdir() if path.name.endswith(".tmp")
    ] == []
    assert [
        path.name
        for path in generation_directory(tmp_path, index).iterdir()
        if path.name.endswith(".tmp")
    ] == []
    assert not index.exists()


# --- The 600 s re-observation --------------------------------------------------------


@pytest.mark.parametrize(("jump", "relooked"), [(0.0, False), (700.0, True)])
def test_a_look_older_than_600_seconds_is_renewed_before_the_link(
    tmp_path: Path, index: Path, jump: float, relooked: bool
) -> None:
    _ = commit_over(OsView(), tmp_path, index, Appending("a"), SteppedClock())
    clock = SteppedClock()
    spy = SpyView(OsView())

    def build(base: pd.DataFrame) -> GenerationBuild[None]:
        spy.calls.append(("build", index))
        clock.now += jump
        return GenerationBuild(
            pd.concat([base, frame_of("b")], ignore_index=True), None
        )

    _ = commit_over(spy, tmp_path, index, build, clock)

    names = [call for call, _ in spy.calls]
    after_build = spy.calls[names.index("build") :]
    until_link = after_build[: [call for call, _ in after_build].index("link")]
    listed = ("list_directory", generation_directory(tmp_path, index)) in until_link
    read = ("read_bytes", index) in until_link
    assert (listed and read) is relooked
    assert listed is read


def test_a_renewal_that_finds_a_newer_record_builds_again_without_linking_the_old_number(
    tmp_path: Path, index: Path
) -> None:
    _ = commit_over(OsView(), tmp_path, index, Appending("a"), SteppedClock())
    clock = SteppedClock()
    spy = SpyView(OsView())
    taken = index_text("a", "x")
    calls = 0

    def build(base: pd.DataFrame) -> GenerationBuild[None]:
        nonlocal calls
        calls += 1
        if calls == 1:
            clock.now += 700.0
            link_record(
                tmp_path,
                index,
                2,
                base=content_digest(index_text("a")),
                digest=content_digest(taken),
            )
            replace_file(index, taken)
        return GenerationBuild(
            pd.concat([base, frame_of("b")], ignore_index=True), None
        )

    _ = commit_over(spy, tmp_path, index, build, clock)

    assert calls == 2
    assert spy.links() == ["3.json"]
    assert index.read_bytes() == index_text("a", "x", "b")


def test_a_fence_whose_newest_record_is_hidden_commits_the_next_generation(
    tmp_path: Path, index: Path
) -> None:
    index.parent.mkdir(parents=True, exist_ok=True)
    share = SimulatedShare(tmp_path)
    reader = share.host("reader")
    reader.faults.hidden_until_changed = True
    _ = commit_over(OS_VIEW, tmp_path, index, Appending("a"), SteppedClock())
    _ = commit_over(
        share.host("writer"), tmp_path, index, Appending("b"), SteppedClock()
    )
    newest = generation_directory(tmp_path, index) / "2.json"
    written_unseen(share, newest, host="writer")

    with visibility_limit(30):
        _ = commit_over(reader, tmp_path, index, Appending("c"), SteppedClock())

    assert index.read_bytes() == index_text("a", "b", "c")
    assert record_numbers(tmp_path, index) == [0, 1, 2, 3]

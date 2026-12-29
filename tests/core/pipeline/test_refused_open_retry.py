"""A caching CIFS client refuses the open of a file another host replaced, with EINVAL.

The fence and the verified readers read an index and its records by digest, so a
read that is absent, stale or refused is read again within the visibility limit.
A shared-mode writer of an untracked index reads it under its lock without a
digest to check against, so a retry there would write over another host's rows,
and it raises the error. A shared-mode write of a tracked index reads its base
through the fence and retries.
"""

from __future__ import annotations

import errno
import os
import shutil
from pathlib import Path

import pandas as pd
import pytest

from mosaic.core.pipeline import generations
from mosaic.core.pipeline.generations import (
    NO_SIDECAR_RULES,
    GenerationBuild,
    IndexGenerationStale,
    commit_generation,
    generation_directory,
    index_is_foreign,
    sidecars_differ,
    verified_index_read,
)
from mosaic.core.pipeline.index_commit import IndexBuild, write_index_file
from mosaic.core.pipeline.index_lock import lock_path_for
from mosaic.core.pipeline.verified_view import (
    ReadNotYetVerified,
    VerifiedView,
    bounded_reads,
    display_reads,
)
from mosaic.core.pipeline.visibility import (
    VISIBILITY_LIMIT_VARIABLE,
    OsView,
    SharedView,
    visibility_limit,
)
from tests.helpers import (
    INDEX_NAME,
    WRITER,
    Appending,
    RecordingView,
    SimulatedShare,
    SteppedClock,
    age_records,
    commit_over,
    index_text,
    key_append,
    records_of,
    rows_build,
    wall_clock_of,
    write_rows_file,
)


@pytest.fixture(autouse=True)
def _no_limit_in_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(VISIBILITY_LIMIT_VARIABLE, raising=False)


@pytest.fixture
def index(tmp_path: Path) -> Path:
    return tmp_path / INDEX_NAME


def _tracked(root: Path, index: Path, *keys: str) -> None:
    for key in keys:
        _ = commit_over(OsView(), root, index, Appending(key), SteppedClock())


def test_a_verified_read_reads_an_index_again_after_a_refused_open(
    tmp_path: Path, index: Path
) -> None:
    _tracked(tmp_path, index, "a", "b")
    host = SimulatedShare(tmp_path).host("reader")
    host.faults.read_outcomes[index] = ["einval", "einval"]
    clock = SteppedClock()

    frame = verified_index_read(host, tmp_path, index, clock=clock, sleep=clock.sleep)

    assert frame["key"].tolist() == ["a", "b"]
    assert clock.sleeps == [1.0, 2.0]


def test_a_verified_read_reads_a_record_again_after_a_refused_open(
    tmp_path: Path, index: Path
) -> None:
    _tracked(tmp_path, index, "a", "b")
    record = generation_directory(tmp_path, index) / "2.json"
    host = SimulatedShare(tmp_path).host("reader")
    host.faults.read_outcomes[record] = ["einval"]
    clock = SteppedClock()

    frame = verified_index_read(host, tmp_path, index, clock=clock, sleep=clock.sleep)

    assert frame["key"].tolist() == ["a", "b"]
    assert clock.sleeps == [1.0]


def test_a_refused_lookup_of_the_next_record_reads_as_no_record_there(
    tmp_path: Path, index: Path
) -> None:
    _tracked(tmp_path, index, "a", "b")
    next_record = generation_directory(tmp_path, index) / "3.json"
    host = SimulatedShare(tmp_path).host("reader")
    host.faults.refused_stats[next_record] = 1
    clock = SteppedClock()

    frame = verified_index_read(host, tmp_path, index, clock=clock, sleep=clock.sleep)

    assert frame["key"].tolist() == ["a", "b"]
    assert clock.sleeps == []


def test_a_refused_open_that_lasts_past_the_limit_is_a_stale_index_and_not_an_os_error(
    tmp_path: Path, index: Path
) -> None:
    _tracked(tmp_path, index, "a")
    host = SimulatedShare(tmp_path).host("reader")
    host.faults.read_outcomes[index] = ["einval"] * 100
    clock = SteppedClock()

    with visibility_limit(5), pytest.raises(IndexGenerationStale):
        _ = verified_index_read(host, tmp_path, index, clock=clock, sleep=clock.sleep)

    assert clock.now >= 5


def test_a_commit_builds_on_the_index_after_a_refused_open(
    tmp_path: Path, index: Path
) -> None:
    _tracked(tmp_path, index, "a")
    host = SimulatedShare(tmp_path).host("writer")
    host.faults.read_outcomes[index] = ["einval"]
    build = Appending("b")
    clock = SteppedClock()

    _ = commit_over(host, tmp_path, index, build, clock)

    assert [base["key"].tolist() for base in build.bases] == [["a"]]
    assert index.read_bytes() == index_text("a", "b")
    assert [record["generation"] for record in records_of(tmp_path, index)] == [0, 1, 2]
    assert clock.sleeps == [1.0]


def test_a_shared_mode_writer_raises_the_refused_open_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    index = tmp_path / "plain" / "index.csv"
    index.parent.mkdir()
    index.write_bytes(index_text("a", "b"))
    real_read_bytes = Path.read_bytes
    reads: list[Path] = []

    def refuse_the_index(path: Path) -> bytes:
        if path == index:
            reads.append(path)
            raise OSError(errno.EINVAL, "Invalid argument", str(path))
        return real_read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", refuse_the_index)

    with pytest.raises(OSError) as raised:
        _ = write_index_file(
            index,
            lambda base: IndexBuild(pd.concat([base, pd.DataFrame({"key": ["c"]})]), 0),
        )

    assert raised.value.errno == errno.EINVAL
    assert reads == [index]
    monkeypatch.undo()
    assert index.read_bytes() == index_text("a", "b")


_SIDECAR = "features/speed/run-a/params.json"


def _tracked_with_a_sidecar(root: Path, index: Path) -> None:
    (root / _SIDECAR).parent.mkdir(parents=True)
    _tracked(root, index, "s")
    _ = commit_over(
        OsView(),
        root,
        index,
        Appending("a", sidecars={_SIDECAR: b'{"a": 1}'}),
        SteppedClock(),
    )


def test_a_commit_reads_a_sidecar_again_after_a_refused_open(
    tmp_path: Path, index: Path
) -> None:
    _tracked_with_a_sidecar(tmp_path, index)
    host = SimulatedShare(tmp_path).host("writer")
    host.faults.read_outcomes[tmp_path / _SIDECAR] = ["einval"]
    clock = SteppedClock()

    _ = commit_over(host, tmp_path, index, Appending("b"), clock)

    assert index.read_bytes() == index_text("s", "a", "b")
    assert (tmp_path / _SIDECAR).read_bytes() == b'{"a": 1}'
    assert clock.sleeps == [1.0]


def test_a_verified_read_reads_a_sidecar_again_after_a_refused_open(
    tmp_path: Path, index: Path
) -> None:
    _tracked_with_a_sidecar(tmp_path, index)
    host = SimulatedShare(tmp_path).host("reader")
    host.faults.read_outcomes[tmp_path / _SIDECAR] = ["einval"]
    clock = SteppedClock()

    frame = verified_index_read(
        host,
        tmp_path,
        index,
        sidecars=[tmp_path / _SIDECAR],
        clock=clock,
        sleep=clock.sleep,
    )

    assert frame["key"].tolist() == ["s", "a"]
    assert clock.sleeps == [1.0]


def _accept(
    view: SharedView, root: Path, index: Path, clock: SteppedClock
) -> list[list[str]]:
    """Commit ``c`` as a commit that accepts a foreign file.

    Returns the keys of each foreign file that the commit was handed.
    """
    accepted: list[list[str]] = []

    def on_foreign(base: pd.DataFrame, _finishes: object) -> GenerationBuild[int]:
        accepted.append(base["key"].tolist() if len(base) else [])
        return Appending("c")(base)

    _ = commit_generation(
        view,
        root,
        index,
        Appending("c"),
        WRITER,
        clock=clock,
        sleep=clock.sleep,
        rules=NO_SIDECAR_RULES,
        wall_clock=wall_clock_of(clock),
        on_foreign=on_foreign,
    )
    return accepted


def _tracked_over_a_file(root: Path, index: Path) -> None:
    """An index whose row ``x`` is from before tracking, so that no record holds it."""
    index.parent.mkdir(parents=True, exist_ok=True)
    _ = index.write_bytes(index_text("x"))
    _tracked(root, index, "s")


def test_an_accepting_commit_does_not_take_a_refused_index_for_an_empty_one(
    tmp_path: Path, index: Path
) -> None:
    _tracked_over_a_file(tmp_path, index)
    host = SimulatedShare(tmp_path).host("writer")
    host.faults.read_outcomes[index] = ["einval"] * 2
    clock = SteppedClock()

    accepted = _accept(host, tmp_path, index, clock)

    assert accepted == []
    assert index.read_bytes() == index_text("x", "s", "c")


def test_an_accepting_commit_takes_a_foreign_index_whole_after_a_refused_open(
    tmp_path: Path, index: Path
) -> None:
    _tracked_over_a_file(tmp_path, index)
    _ = index.write_bytes(index_text("x", "hand"))
    host = SimulatedShare(tmp_path).host("writer")
    host.faults.read_outcomes[index] = ["einval"] * 2
    clock = SteppedClock()

    accepted = _accept(host, tmp_path, index, clock)

    assert accepted == [["x", "hand"]]
    assert index.read_bytes() == index_text("x", "hand", "c")


def test_the_first_commit_of_an_untracked_index_waits_after_a_refused_open(
    tmp_path: Path, index: Path
) -> None:
    index.parent.mkdir(parents=True, exist_ok=True)
    _ = index.write_bytes(index_text("x", "y"))
    host = SimulatedShare(tmp_path).host("writer")
    host.faults.read_outcomes[index] = ["einval"]
    clock = SteppedClock()

    _ = commit_over(host, tmp_path, index, Appending("a"), clock)

    assert index.read_bytes() == index_text("x", "y", "a")
    assert clock.sleeps == [1.0]


def test_a_verified_read_of_an_untracked_index_waits_after_a_refused_open(
    tmp_path: Path, index: Path
) -> None:
    index.parent.mkdir(parents=True, exist_ok=True)
    _ = index.write_bytes(index_text("x"))
    host = SimulatedShare(tmp_path).host("reader")
    host.faults.read_outcomes[index] = ["einval"]
    clock = SteppedClock()

    frame = verified_index_read(host, tmp_path, index, clock=clock, sleep=clock.sleep)

    assert frame["key"].tolist() == ["x"]


@pytest.mark.parametrize("foreign", [False, True])
def test_a_refused_open_does_not_decide_whether_an_index_is_foreign(
    tmp_path: Path, index: Path, foreign: bool
) -> None:
    _tracked_over_a_file(tmp_path, index)
    if foreign:
        _ = index.write_bytes(index_text("x", "hand"))
    host = SimulatedShare(tmp_path).host("writer")
    host.faults.read_outcomes[index] = ["einval"] * 2
    clock = SteppedClock()

    found = index_is_foreign(host, tmp_path, index, clock=clock, sleep=clock.sleep)

    assert found is foreign
    assert clock.sleeps == [1.0, 2.0]


def test_an_index_that_stays_refused_is_not_called_foreign_or_matching(
    tmp_path: Path, index: Path
) -> None:
    _tracked_over_a_file(tmp_path, index)
    host = SimulatedShare(tmp_path).host("writer")
    host.faults.read_outcomes[index] = ["einval"] * 100
    clock = SteppedClock()

    with (
        visibility_limit(5),
        pytest.raises(IndexGenerationStale, match="refused to open"),
    ):
        _ = index_is_foreign(host, tmp_path, index, clock=clock, sleep=clock.sleep)


@pytest.mark.parametrize("damage", ["absent", "empty"])
def test_an_accepting_commit_takes_an_index_that_is_absent_or_empty_at_once(
    tmp_path: Path, index: Path, damage: str
) -> None:
    _tracked_over_a_file(tmp_path, index)
    if damage == "absent":
        index.unlink()
    else:
        _ = index.write_bytes(b"")
    clock = SteppedClock()

    accepted = _accept(OsView(), tmp_path, index, clock)

    assert accepted == [[]]
    assert index.read_bytes() == index_text("c")
    assert clock.sleeps == []


def test_an_accepting_commit_refused_past_the_limit_writes_nothing_and_names_no_command(
    tmp_path: Path, index: Path
) -> None:
    _tracked_over_a_file(tmp_path, index)
    host = SimulatedShare(tmp_path).host("writer")
    host.faults.read_outcomes[index] = ["einval"] * 100

    with (
        visibility_limit(5),
        pytest.raises(IndexGenerationStale, match="refused to open") as refused,
    ):
        _ = _accept(host, tmp_path, index, SteppedClock())

    assert refused.value.command is None
    assert refused.value.digest is None
    assert "--accept-current" not in str(refused.value)
    assert index.read_bytes() == index_text("x", "s")
    assert [record["generation"] for record in records_of(tmp_path, index)] == [0, 1]


def test_an_accepting_commit_takes_nothing_from_an_open_refused_after_its_repair(
    tmp_path: Path, index: Path
) -> None:
    index.parent.mkdir(parents=True, exist_ok=True)
    _ = index.write_bytes(index_text("x"))
    before = index.read_bytes()
    file = write_rows_file(tmp_path, "1", [key_append(INDEX_NAME, "s")])
    _ = commit_over(
        OsView(),
        tmp_path,
        index,
        rows_build(tmp_path, file, 1, 1, INDEX_NAME),
        SteppedClock(),
    )
    published = index.read_bytes()
    _ = index.write_bytes(before)
    view = RecordingView(OsView())
    clock = SteppedClock()
    repaired_at: list[float] = []

    def refuse_after_the_repair(operation: str, path: Path) -> None:
        if path != index:
            return
        if operation == "rename":
            repaired_at.append(clock.now)
        elif operation == "read_bytes" and repaired_at == [clock.now]:
            raise OSError(errno.EINVAL, "Invalid argument", str(path))

    view.hook = refuse_after_the_repair

    with pytest.raises(IndexGenerationStale, match="refused to open"):
        _ = _accept(view, tmp_path, index, clock)

    assert len(repaired_at) == 1
    assert index.read_bytes() == published
    assert [record["generation"] for record in records_of(tmp_path, index)] == [0, 1]


def test_an_accepting_commit_takes_no_absence_that_a_refused_second_read_follows(
    tmp_path: Path, index: Path
) -> None:
    _tracked_over_a_file(tmp_path, index)
    host = SimulatedShare(tmp_path).host("writer")
    host.faults.read_outcomes[index] = ["enoent", "einval"]

    accepted = _accept(host, tmp_path, index, SteppedClock())

    assert accepted == []
    assert index.read_bytes() == index_text("x", "s", "c")


def _refuse_one_os_open(monkeypatch: pytest.MonkeyPatch, target: Path) -> list[Path]:
    """Refuse the next ``os.open`` of *target*, and return the refusals."""
    real_open = os.open
    refusals: list[Path] = []

    def refuse_once(
        path: str | Path, flags: int, mode: int = 0o777, *, dir_fd: int | None = None
    ) -> int:
        if Path(path) == target and not refusals:
            refusals.append(target)
            raise OSError(errno.EINVAL, "Invalid argument", str(path))
        return real_open(path, flags, mode, dir_fd=dir_fd)

    monkeypatch.setattr(os, "open", refuse_once)
    return refusals


def test_a_commit_waits_when_its_lock_cannot_open_the_index(
    tmp_path: Path, index: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _tracked(tmp_path, index, "a")
    refusals = _refuse_one_os_open(monkeypatch, index.resolve())
    clock = SteppedClock()

    _ = commit_over(OsView(), tmp_path, index, Appending("b"), clock)

    assert len(refusals) == 1
    assert index.read_bytes() == index_text("a", "b")
    assert clock.sleeps == [1.0]


def test_a_commit_raises_when_its_lock_file_cannot_be_opened(
    tmp_path: Path, index: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _tracked(tmp_path, index, "a")
    refusals = _refuse_one_os_open(monkeypatch, lock_path_for(index.resolve()))

    with pytest.raises(OSError, match="Invalid argument"):
        _ = commit_over(OsView(), tmp_path, index, Appending("b"), SteppedClock())

    assert len(refusals) == 1
    assert index.read_bytes() == index_text("a")


def test_an_error_after_the_commit_is_raised_and_the_build_does_not_run_again(
    tmp_path: Path, index: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(path: Path) -> None:
        raise OSError(errno.EINVAL, "Invalid argument", str(path))

    monkeypatch.setattr(generations, "remove_empty_index", refuse)
    build = Appending("a")

    with pytest.raises(OSError, match="Invalid argument"):
        _ = commit_over(OsView(), tmp_path, index, build, SteppedClock())

    assert len(build.bases) == 1
    assert index.read_bytes() == index_text("a")


def _keys(frame: pd.DataFrame) -> list[str]:
    return frame["key"].tolist() if len(frame) else []


def test_the_view_waits_for_an_index_first_tracked_while_absent(
    tmp_path: Path, index: Path
) -> None:
    # Record 0 has the digest of an empty file, which a refused open must not match.
    _tracked(tmp_path, index, "a", "b")
    host = SimulatedShare(tmp_path).host("reader")
    host.faults.read_outcomes[index] = ["einval"] * 2
    clock = SteppedClock()

    frame = VerifiedView().read(index, view=host, clock=clock, sleep=clock.sleep)

    assert _keys(frame) == ["a", "b"]
    assert clock.sleeps == [1.0]


@pytest.mark.parametrize("over_a_file", [False, True])
def test_the_view_refused_past_the_limit_names_no_command(
    tmp_path: Path, index: Path, over_a_file: bool
) -> None:
    if over_a_file:
        _tracked_over_a_file(tmp_path, index)
    else:
        _tracked(tmp_path, index, "a")
    host = SimulatedShare(tmp_path).host("reader")
    host.faults.read_outcomes[index] = ["einval"] * 100
    clock = SteppedClock()

    with (
        visibility_limit(5),
        pytest.raises(IndexGenerationStale, match="refused to open") as refused,
    ):
        _ = VerifiedView().read(index, view=host, clock=clock, sleep=clock.sleep)

    assert refused.value.command is None
    assert refused.value.digest is None
    assert "--accept-current" not in str(refused.value)
    assert clock.now >= 5


def test_the_view_reads_its_verified_frame_through_a_refused_open(
    tmp_path: Path, index: Path
) -> None:
    _tracked(tmp_path, index, "a", "b")
    host = SimulatedShare(tmp_path).host("reader")
    clock = SteppedClock()
    view = VerifiedView()
    _ = view.read(index, view=host, clock=clock, sleep=clock.sleep)
    host.faults.read_outcomes[index] = ["einval"] * 2

    verified = view.read(index, view=host, clock=clock, sleep=clock.sleep)
    with display_reads():
        shown = view.read(index, view=host, clock=clock, sleep=clock.sleep)

    assert _keys(verified) == ["a", "b"]
    assert _keys(shown) == ["a", "b"]
    assert clock.sleeps == []


def test_the_view_reads_no_frame_of_a_dataset_made_again_through_a_refused_open(
    tmp_path: Path, index: Path
) -> None:
    _tracked(tmp_path, index, "a", "b", "c")
    clock = SteppedClock()
    view = VerifiedView()
    _ = view.read(index, clock=clock, sleep=clock.sleep)
    shutil.rmtree(tmp_path / ".mosaic")
    index.unlink()
    _tracked(tmp_path, index, "x")
    host = SimulatedShare(tmp_path).host("reader")
    host.faults.read_outcomes[index] = ["einval"] * 2

    frame = view.read(index, view=host, clock=clock, sleep=clock.sleep)

    assert _keys(frame) == ["x"]
    assert clock.sleeps == [1.0]


def test_a_display_read_of_a_refused_index_never_waits(
    tmp_path: Path, index: Path
) -> None:
    _tracked(tmp_path, index, "a")
    host = SimulatedShare(tmp_path).host("reader")
    host.faults.read_outcomes[index] = ["einval"]
    clock = SteppedClock()
    view = VerifiedView()

    with display_reads():
        frame = view.read(index, view=host, clock=clock, sleep=clock.sleep)

    assert _keys(frame) == []
    assert clock.sleeps == []
    assert view.held_generation(index) is None


def test_a_refused_open_after_a_good_read_starts_a_wait_of_its_own(
    tmp_path: Path, index: Path
) -> None:
    _tracked(tmp_path, index, "a")
    host = SimulatedShare(tmp_path).host("reader")
    clock = SteppedClock()
    view = VerifiedView()

    for _ in range(2):
        host.faults.read_outcomes[index] = ["einval"] * 2
        with visibility_limit(5), bounded_reads(clock.now + 100.0):
            frame = view.verify(
                index, generation=1, view=host, clock=clock, sleep=clock.sleep
            )
        assert _keys(frame) == ["a"]
        clock.now += 100.0

    assert clock.sleeps == [1.0, 1.0]


def test_the_first_sight_of_a_refused_open_carries_over_to_the_next_process(
    tmp_path: Path, index: Path
) -> None:
    _tracked(tmp_path, index, "a")
    host = SimulatedShare(tmp_path).host("reader")
    host.faults.read_outcomes[index] = ["einval"] * 100
    clock = SteppedClock()

    with (
        visibility_limit(20),
        bounded_reads(5.0),
        pytest.raises(ReadNotYetVerified) as waiting,
    ):
        _ = VerifiedView().read(index, view=host, clock=clock, sleep=clock.sleep)
    clock.now = 20.0
    waited = len(clock.sleeps)

    with (
        visibility_limit(20),
        bounded_reads(
            clock.now + 5.0,
            unverified_since=waiting.value.unverified_since,
            unverified_digest=waiting.value.digest,
        ),
        pytest.raises(IndexGenerationStale, match="refused to open"),
    ):
        _ = VerifiedView().read(index, view=host, clock=clock, sleep=clock.sleep)

    assert len(clock.sleeps) == waited


def test_a_display_read_leaves_the_wait_of_a_refused_index_as_it_was(
    tmp_path: Path, index: Path
) -> None:
    _tracked(tmp_path, index, "a")
    host = SimulatedShare(tmp_path).host("reader")
    host.faults.read_outcomes[index] = ["einval"] * 100
    clock = SteppedClock()
    view = VerifiedView()
    with visibility_limit(20):
        with bounded_reads(5.0), pytest.raises(ReadNotYetVerified):
            _ = view.read(index, view=host, clock=clock, sleep=clock.sleep)
        with display_reads():
            _ = view.read(index, view=host, clock=clock, sleep=clock.sleep)
        clock.now = 20.0
        waited = len(clock.sleeps)

        with pytest.raises(IndexGenerationStale, match="refused to open"):
            _ = view.read(index, view=host, clock=clock, sleep=clock.sleep)

    assert len(clock.sleeps) == waited


def test_each_refused_open_of_a_sidecar_waits_a_window_of_its_own(
    tmp_path: Path, index: Path
) -> None:
    _tracked_with_a_sidecar(tmp_path, index)
    sidecar = tmp_path / _SIDECAR
    host = SimulatedShare(tmp_path).host("reader")
    clock = SteppedClock()
    view = VerifiedView()

    for _ in range(2):
        host.faults.read_outcomes[sidecar] = ["einval"] * 2
        with visibility_limit(5):
            data = view.read_sidecar(
                sidecar, index=index, view=host, clock=clock, sleep=clock.sleep
            )
        assert data == b'{"a": 1}'
        clock.now += 100.0

    assert clock.sleeps == [1.0, 1.0]


def test_a_sidecar_refused_past_the_limit_names_no_command(
    tmp_path: Path, index: Path
) -> None:
    _tracked_with_a_sidecar(tmp_path, index)
    sidecar = tmp_path / _SIDECAR
    host = SimulatedShare(tmp_path).host("reader")
    host.faults.read_outcomes[sidecar] = ["einval"] * 100
    clock = SteppedClock()

    with (
        visibility_limit(5),
        pytest.raises(IndexGenerationStale, match="refused to open") as refused,
    ):
        _ = VerifiedView().read_sidecar(
            sidecar, index=index, view=host, clock=clock, sleep=clock.sleep
        )

    assert refused.value.command is None
    assert refused.value.digest is None
    assert refused.value.path == sidecar
    assert _SIDECAR in str(refused.value)
    assert "--accept-current" not in str(refused.value)
    assert clock.now >= 5


def test_a_verified_read_of_a_sidecar_refused_past_the_limit_names_no_command(
    tmp_path: Path, index: Path
) -> None:
    _tracked_with_a_sidecar(tmp_path, index)
    sidecar = tmp_path / _SIDECAR
    host = SimulatedShare(tmp_path).host("reader")
    host.faults.read_outcomes[sidecar] = ["einval"] * 100
    clock = SteppedClock()

    with (
        visibility_limit(5),
        pytest.raises(IndexGenerationStale, match="refused to open") as refused,
    ):
        _ = verified_index_read(
            host,
            tmp_path,
            index,
            sidecars=[sidecar],
            clock=clock,
            sleep=clock.sleep,
        )

    assert refused.value.command is None
    assert _SIDECAR in str(refused.value)
    assert "--accept-current" not in str(refused.value)


def test_a_sidecar_that_is_gone_still_names_the_command(
    tmp_path: Path, index: Path
) -> None:
    _tracked_with_a_sidecar(tmp_path, index)
    (tmp_path / _SIDECAR).unlink()
    clock = SteppedClock()

    with visibility_limit(5), pytest.raises(IndexGenerationStale) as refused:
        _ = VerifiedView().read_sidecar(
            tmp_path / _SIDECAR, index=index, clock=clock, sleep=clock.sleep
        )

    assert refused.value.command is not None
    assert "--accept-current" in refused.value.command


def test_a_commit_over_a_sidecar_refused_past_the_limit_names_no_command(
    tmp_path: Path, index: Path
) -> None:
    _tracked_with_a_sidecar(tmp_path, index)
    sidecar = tmp_path / _SIDECAR
    host = SimulatedShare(tmp_path).host("writer")
    host.faults.read_outcomes[sidecar] = ["einval"] * 100
    clock = SteppedClock()

    with (
        visibility_limit(5),
        pytest.raises(IndexGenerationStale, match="refused to open") as refused,
    ):
        _ = commit_over(host, tmp_path, index, Appending("b"), clock)

    assert refused.value.command is None
    assert refused.value.digest is None
    assert refused.value.path == sidecar
    assert _SIDECAR in str(refused.value)
    assert "--accept-current" not in str(refused.value)
    assert clock.now >= 5
    assert index.read_bytes() == index_text("s", "a")


def test_a_repair_beside_a_refused_sidecar_waits_after_its_writer_is_gone(
    tmp_path: Path, index: Path
) -> None:
    """A repair that is due reads the sidecar, and a refusal is no damage to repair."""
    _tracked_with_a_sidecar(tmp_path, index)
    age_records(tmp_path, index, 2)
    host = SimulatedShare(tmp_path).host("writer")
    host.faults.read_outcomes[tmp_path / _SIDECAR] = ["einval"] * 100

    with (
        visibility_limit(5),
        pytest.raises(IndexGenerationStale, match="refused to open") as refused,
    ):
        _ = commit_over(host, tmp_path, index, Appending("b"), SteppedClock())

    assert refused.value.command is None
    assert (tmp_path / _SIDECAR).read_bytes() == b'{"a": 1}'


def test_a_commit_beside_a_sidecar_that_differs_still_names_the_command(
    tmp_path: Path, index: Path
) -> None:
    _tracked_with_a_sidecar(tmp_path, index)
    _ = (tmp_path / _SIDECAR).write_bytes(b'{"a": 2}')

    with visibility_limit(5), pytest.raises(IndexGenerationStale) as refused:
        _ = commit_over(OsView(), tmp_path, index, Appending("b"), SteppedClock())

    assert refused.value.command is not None
    assert "--accept-current" in refused.value.command


def _edited_sidecar(root: Path, index: Path) -> Path:
    """The sidecar of a tracked index, edited so that no record names its digest."""
    _tracked_with_a_sidecar(root, index)
    sidecar = root / _SIDECAR
    _ = sidecar.write_bytes(b'{"a": 2}')
    return sidecar


def _accept_sidecars(
    view: SharedView, root: Path, index: Path, clock: SteppedClock
) -> list[str]:
    """Commit as a commit that accepts sidecars alone, and return those it took up."""
    adopted: list[str] = []

    def note(names: tuple[str, ...]) -> None:
        adopted[:] = names

    _ = commit_generation(
        view,
        root,
        index,
        lambda _base: GenerationBuild(None, 0),
        WRITER,
        clock=clock,
        sleep=clock.sleep,
        rules=NO_SIDECAR_RULES,
        wall_clock=wall_clock_of(clock),
        on_foreign=lambda _base, _finishes: GenerationBuild(None, 0),
        on_sidecars=lambda: 0,
        on_adopted=note,
    )
    return adopted


@pytest.mark.parametrize("foreign", [False, True])
def test_an_accepting_commit_takes_up_a_sidecar_after_a_refused_open(
    tmp_path: Path, index: Path, foreign: bool
) -> None:
    sidecar = _edited_sidecar(tmp_path, index)
    if foreign:
        _ = index.write_bytes(index_text("s", "a", "hand"))
    host = SimulatedShare(tmp_path).host("writer")
    host.faults.read_outcomes[sidecar] = ["einval"]
    clock = SteppedClock()

    adopted = _accept_sidecars(host, tmp_path, index, clock)

    assert adopted == [_SIDECAR]
    assert clock.sleeps == [1.0]
    assert sidecar.read_bytes() == b'{"a": 2}'


def test_an_accepting_commit_beside_a_refused_sidecar_takes_nothing(
    tmp_path: Path, index: Path
) -> None:
    sidecar = _edited_sidecar(tmp_path, index)
    records = records_of(tmp_path, index)
    host = SimulatedShare(tmp_path).host("writer")
    host.faults.read_outcomes[sidecar] = ["einval"] * 100

    with (
        visibility_limit(5),
        pytest.raises(IndexGenerationStale, match="refused to open") as refused,
    ):
        _ = _accept_sidecars(host, tmp_path, index, SteppedClock())

    assert refused.value.command is None
    assert refused.value.path == sidecar
    assert records_of(tmp_path, index) == records


@pytest.mark.parametrize("edited", [False, True])
def test_a_refused_open_does_not_decide_whether_a_sidecar_differs(
    tmp_path: Path, index: Path, edited: bool
) -> None:
    if edited:
        sidecar = _edited_sidecar(tmp_path, index)
    else:
        _tracked_with_a_sidecar(tmp_path, index)
        sidecar = tmp_path / _SIDECAR
    host = SimulatedShare(tmp_path).host("writer")
    host.faults.read_outcomes[sidecar] = ["einval"] * 2
    clock = SteppedClock()

    found = sidecars_differ(host, tmp_path, index, clock=clock, sleep=clock.sleep)

    assert found == ((_SIDECAR,) if edited else ())
    assert clock.sleeps == [1.0, 2.0]


def test_a_sidecar_that_stays_refused_is_not_called_different(
    tmp_path: Path, index: Path
) -> None:
    sidecar = _edited_sidecar(tmp_path, index)
    host = SimulatedShare(tmp_path).host("writer")
    host.faults.read_outcomes[sidecar] = ["einval"] * 100
    clock = SteppedClock()

    with (
        visibility_limit(5),
        pytest.raises(IndexGenerationStale, match="refused to open") as refused,
    ):
        _ = sidecars_differ(host, tmp_path, index, clock=clock, sleep=clock.sleep)

    assert refused.value.command is None
    assert refused.value.path == sidecar

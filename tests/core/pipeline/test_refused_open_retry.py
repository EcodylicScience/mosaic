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
from pathlib import Path

import pandas as pd
import pytest

from mosaic.core.pipeline.generations import (
    IndexGenerationStale,
    generation_directory,
    verified_index_read,
)
from mosaic.core.pipeline.index_commit import IndexBuild, write_index_file
from mosaic.core.pipeline.visibility import (
    VISIBILITY_LIMIT_VARIABLE,
    OsView,
    visibility_limit,
)
from tests.helpers import (
    INDEX_NAME,
    Appending,
    SimulatedShare,
    SteppedClock,
    commit_over,
    index_text,
    records_of,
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

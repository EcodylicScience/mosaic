"""The expected record: the entries a batch owes, written once beside its rows files.

``.mosaic/rows/<batch>/expected-entries.json`` is created once, as a generation record
is: a complete temporary file linked to the name. A second writer reads what is there
and returns when it holds the same entries.
"""

from __future__ import annotations

import errno
import json
import os
import re
import stat
from collections.abc import Iterator
from pathlib import Path
from typing import Final

import pytest

from mosaic.core.dataset import Dataset
from mosaic.core.pipeline.commit import refuse_uncommitted_rows
from mosaic.core.pipeline.expected_entries import (
    ExpectedEntriesDiffer,
    read_expected_entries,
    write_expected_entries,
)
from mosaic.core.pipeline.generations import IndexFenceUnsupported
from mosaic.core.pipeline.index_commit import forget_pending
from mosaic.core.pipeline.visibility import (
    OS_VIEW,
    OsView,
    VISIBILITY_LIMIT_VARIABLE,
    visibility_limit,
)
from tests.helpers import (
    BATCH,
    INDEX_NAME,
    commit_expecting,
    execution_id,
    expected_record_path,
    key_append,
    SimulatedShare,
    make_dataset,
    write_attempt,
    written_unseen,
)


WRITER: Final = "mosaic-queue 0.8.0"
TASKS: Final = {
    "0": [("g", "s1"), ("g", "s2")],
    "1": [("g", "s3")],
}
STORED: Final = {
    "0": (("g", "s1"), ("g", "s2")),
    "1": (("g", "s3"),),
}


@pytest.fixture(autouse=True)
def a_short_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, "30")
    forget_pending()


@pytest.fixture
def ds(tmp_path: Path) -> Dataset:
    return make_dataset(tmp_path)


@pytest.fixture
def umask(request: pytest.FixtureRequest) -> Iterator[int]:
    """Set the process umask to the parametrized value for one test."""
    value: int = request.param
    previous = os.umask(value)
    try:
        yield value
    finally:
        _ = os.umask(previous)


class _Competitor(OsView):
    """A view whose link finds the name taken by another writer's record."""

    def __init__(self, base_dir: Path, tasks: dict[str, list[tuple[str, ...]]]) -> None:
        self.base_dir = base_dir
        self.tasks = tasks

    def link(self, source: Path, target: Path) -> None:
        _ = write_expected_entries(
            self.base_dir, BATCH, self.tasks, written_by="another writer"
        )
        super().link(source, target)


class _Torn(Exception):
    """The writer died at the link."""


class _DiesAtTheLink(OsView):
    """A view that checks the source is complete, then dies instead of linking."""

    def __init__(self) -> None:
        self.seen: list[bytes] = []
        self.named: list[bool] = []

    def link(self, source: Path, target: Path) -> None:
        self.seen.append(source.read_bytes())
        self.named.append(target.exists())
        raise _Torn


class _RefusesLinks(OsView):
    """A view of a mount that refuses hard links."""

    def __init__(self, code: int) -> None:
        self.code = code

    def link(self, source: Path, target: Path) -> None:
        raise OSError(self.code, os.strerror(self.code), str(target))


def test_a_record_is_read_back_as_it_was_written(ds: Dataset) -> None:
    written = write_expected_entries(ds.base_dir, BATCH, TASKS, written_by=WRITER)

    read = read_expected_entries(ds.base_dir, BATCH)

    assert read == written
    assert read is not None
    assert read.batch == BATCH
    assert read.written_by == WRITER
    assert read.tasks == STORED
    assert read.entries == {("g", "s1"), ("g", "s2"), ("g", "s3")}
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", read.at)


def test_the_file_holds_the_documented_json(ds: Dataset) -> None:
    written = write_expected_entries(ds.base_dir, BATCH, TASKS, written_by=WRITER)

    text = expected_record_path(ds.base_dir, BATCH).read_text(encoding="ascii")

    assert json.loads(text) == {
        "expected_format": 1,
        "batch": BATCH,
        "written_by": WRITER,
        "at": written.at,
        "tasks": {"0": [["g", "s1"], ["g", "s2"]], "1": [["g", "s3"]]},
    }


def test_an_absent_record_reads_as_none(ds: Dataset) -> None:
    assert read_expected_entries(ds.base_dir, BATCH) is None


def test_an_entry_names_a_camera_where_the_writer_knows_it(ds: Dataset) -> None:
    tasks = {"": [("g", "s1", "left"), ("g", "s2")]}

    _ = write_expected_entries(ds.base_dir, BATCH, tasks, written_by=WRITER)

    read = read_expected_entries(ds.base_dir, BATCH)
    assert read is not None
    assert read.tasks == {"": (("g", "s1", "left"), ("g", "s2"))}
    on_disk = json.loads(
        expected_record_path(ds.base_dir, BATCH).read_text(encoding="ascii")
    )
    assert on_disk["tasks"] == {"": [["g", "s1", "left"], ["g", "s2"]]}


def test_an_entry_may_name_the_empty_group(ds: Dataset) -> None:
    tasks = {"": [("", "s1"), ("", "s1", "cam")]}

    written = write_expected_entries(ds.base_dir, BATCH, tasks, written_by=WRITER)

    read = read_expected_entries(ds.base_dir, BATCH)
    assert read == written
    assert read is not None
    assert read.tasks == {"": (("", "s1"), ("", "s1", "cam"))}
    on_disk = json.loads(
        expected_record_path(ds.base_dir, BATCH).read_text(encoding="ascii")
    )
    assert on_disk["tasks"] == {"": [["", "s1"], ["", "s1", "cam"]]}


def test_a_producer_of_one_row_per_run_writes_no_tasks(ds: Dataset) -> None:
    written = write_expected_entries(ds.base_dir, BATCH, None, written_by=WRITER)

    assert written.tasks is None
    assert written.entries == frozenset()
    on_disk = json.loads(
        expected_record_path(ds.base_dir, BATCH).read_text(encoding="ascii")
    )
    assert on_disk["tasks"] is None
    read = read_expected_entries(ds.base_dir, BATCH)
    assert read is not None
    assert read.tasks is None


def test_a_second_identical_write_returns_the_record_and_changes_nothing(
    ds: Dataset,
) -> None:
    first = write_expected_entries(ds.base_dir, BATCH, TASKS, written_by=WRITER)
    before = expected_record_path(ds.base_dir, BATCH).read_bytes()
    inode = expected_record_path(ds.base_dir, BATCH).stat().st_ino

    second = write_expected_entries(
        ds.base_dir, BATCH, TASKS, written_by="a later writer"
    )

    assert second == first
    assert expected_record_path(ds.base_dir, BATCH).read_bytes() == before
    assert expected_record_path(ds.base_dir, BATCH).stat().st_ino == inode


def test_the_order_of_the_entries_does_not_make_a_write_differ(ds: Dataset) -> None:
    first = write_expected_entries(ds.base_dir, BATCH, TASKS, written_by=WRITER)
    shuffled = {"1": [("g", "s3"), ("g", "s3")], "0": [("g", "s2"), ("g", "s1")]}

    second = write_expected_entries(ds.base_dir, BATCH, shuffled, written_by=WRITER)

    assert second == first


@pytest.mark.parametrize(
    "other",
    [
        {"0": [("g", "s1"), ("g", "s2")], "1": [("g", "s4")]},
        {"0": [("g", "s1"), ("g", "s2")]},
        {"0": [("g", "s1")], "1": [("g", "s2"), ("g", "s3")]},
        None,
    ],
)
def test_a_write_of_other_entries_raises_and_leaves_the_record(
    ds: Dataset, other: dict[str, list[tuple[str, ...]]] | None
) -> None:
    _ = write_expected_entries(ds.base_dir, BATCH, TASKS, written_by=WRITER)
    before = expected_record_path(ds.base_dir, BATCH).read_bytes()

    with pytest.raises(ExpectedEntriesDiffer) as raised:
        _ = write_expected_entries(ds.base_dir, BATCH, other, written_by=WRITER)

    assert BATCH in str(raised.value)
    assert expected_record_path(ds.base_dir, BATCH).read_bytes() == before


def test_a_producer_of_one_row_per_run_differs_from_a_record_of_entries(
    ds: Dataset,
) -> None:
    _ = write_expected_entries(ds.base_dir, BATCH, None, written_by=WRITER)

    with pytest.raises(ExpectedEntriesDiffer):
        _ = write_expected_entries(ds.base_dir, BATCH, TASKS, written_by=WRITER)


def test_an_adopting_writer_takes_what_it_finds(ds: Dataset) -> None:
    first = write_expected_entries(ds.base_dir, BATCH, TASKS, written_by=WRITER)
    before = expected_record_path(ds.base_dir, BATCH).read_bytes()

    adopted = write_expected_entries(
        ds.base_dir,
        BATCH,
        {"": [("other", "entry")]},
        written_by="mosaic 1",
        adopt=True,
    )

    assert adopted == first
    assert expected_record_path(ds.base_dir, BATCH).read_bytes() == before


def test_an_adopting_writer_writes_when_nothing_is_there(ds: Dataset) -> None:
    written = write_expected_entries(
        ds.base_dir, BATCH, {"": [("g", "s1")]}, written_by="mosaic 1", adopt=True
    )

    assert read_expected_entries(ds.base_dir, BATCH) == written
    assert written.written_by == "mosaic 1"


def test_a_writer_that_loses_the_link_returns_when_the_winner_holds_its_entries(
    ds: Dataset,
) -> None:
    view = _Competitor(
        ds.base_dir, {"0": [("g", "s2"), ("g", "s1")], "1": [("g", "s3")]}
    )

    written = write_expected_entries(
        ds.base_dir, BATCH, TASKS, written_by=WRITER, view=view
    )

    assert written.written_by == "another writer"
    assert read_expected_entries(ds.base_dir, BATCH) == written


def test_a_writer_that_loses_the_link_raises_when_the_winner_holds_others(
    ds: Dataset,
) -> None:
    view = _Competitor(ds.base_dir, {"0": [("g", "other")]})

    with pytest.raises(ExpectedEntriesDiffer):
        _ = write_expected_entries(
            ds.base_dir, BATCH, TASKS, written_by=WRITER, view=view
        )

    read = read_expected_entries(ds.base_dir, BATCH)
    assert read is not None
    assert read.written_by == "another writer"


def test_an_adopting_writer_that_loses_the_link_takes_the_winners_record(
    ds: Dataset,
) -> None:
    view = _Competitor(ds.base_dir, {"0": [("g", "other")]})

    written = write_expected_entries(
        ds.base_dir, BATCH, TASKS, written_by=WRITER, adopt=True, view=view
    )

    assert written.written_by == "another writer"
    assert written.tasks == {"0": (("g", "other"),)}


def test_a_torn_temp_file_is_never_visible_under_the_name(ds: Dataset) -> None:
    view = _DiesAtTheLink()

    with pytest.raises(_Torn):
        _ = write_expected_entries(
            ds.base_dir, BATCH, TASKS, written_by=WRITER, view=view
        )

    (complete,) = view.seen
    assert json.loads(complete)["tasks"] == {
        "0": [["g", "s1"], ["g", "s2"]],
        "1": [["g", "s3"]],
    }
    assert view.named == [False]
    assert not expected_record_path(ds.base_dir, BATCH).exists()
    assert read_expected_entries(ds.base_dir, BATCH) is None


@pytest.mark.parametrize("code", [errno.EPERM, errno.EOPNOTSUPP])
def test_a_mount_that_refuses_hard_links_is_unsupported_and_leaves_nothing_behind(
    ds: Dataset, code: int
) -> None:
    with pytest.raises(IndexFenceUnsupported) as raised:
        _ = write_expected_entries(
            ds.base_dir, BATCH, TASKS, written_by=WRITER, view=_RefusesLinks(code)
        )

    message = str(raised.value)
    assert str(expected_record_path(ds.base_dir, BATCH).parent.resolve()) in message
    assert "hard link" in message
    assert (
        sorted(
            entry.name
            for entry in expected_record_path(ds.base_dir, BATCH).parent.iterdir()
        )
        == []
    )
    assert read_expected_entries(ds.base_dir, BATCH) is None


def test_a_write_leaves_no_temp_file_beside_the_record(ds: Dataset) -> None:
    _ = write_expected_entries(ds.base_dir, BATCH, TASKS, written_by=WRITER)
    _ = write_expected_entries(ds.base_dir, BATCH, TASKS, written_by=WRITER)

    names = sorted(
        entry.name
        for entry in expected_record_path(ds.base_dir, BATCH).parent.iterdir()
    )

    assert names == ["expected-entries.json"]


@pytest.mark.parametrize(
    ("umask", "file_mode", "directory_mode"),
    [(0o002, 0o664, 0o775), (0o027, 0o640, 0o750), (0o077, 0o600, 0o700)],
    indirect=["umask"],
)
def test_the_modes_are_the_open_modes_reduced_by_the_umask(
    ds: Dataset, umask: int, file_mode: int, directory_mode: int
) -> None:
    _ = umask

    _ = write_expected_entries(ds.base_dir, BATCH, TASKS, written_by=WRITER)

    path = expected_record_path(ds.base_dir, BATCH)
    assert stat.S_IMODE(path.stat().st_mode) == file_mode
    assert stat.S_IMODE(path.parent.stat().st_mode) == directory_mode


def test_a_record_that_a_host_cannot_see_reads_as_absent(tmp_path: Path) -> None:
    share = SimulatedShare(tmp_path)
    writer = share.host("writer")
    reader = share.host("reader")
    _ = make_dataset(tmp_path)
    _ = write_expected_entries(tmp_path, BATCH, TASKS, written_by=WRITER, view=writer)
    reader.faults.read_outcomes[expected_record_path(tmp_path, BATCH)] = ["enoent"]

    hidden = read_expected_entries(tmp_path, BATCH, view=reader)
    seen = read_expected_entries(tmp_path, BATCH, view=reader)

    assert hidden is None
    assert seen is not None
    assert seen.tasks == STORED


def test_a_refused_open_reads_as_absent(tmp_path: Path) -> None:
    share = SimulatedShare(tmp_path)
    reader = share.host("reader")
    _ = make_dataset(tmp_path)
    _ = write_expected_entries(tmp_path, BATCH, TASKS, written_by=WRITER)
    reader.faults.read_outcomes[expected_record_path(tmp_path, BATCH)] = ["einval"]

    assert read_expected_entries(tmp_path, BATCH, view=reader) is None


@pytest.mark.parametrize(
    "text",
    [
        "",
        "{",
        "[]",
        '{"expected_format": 2, "batch": "array-9001", "written_by": "w", '
        '"at": "t", "tasks": null}',
        '{"expected_format": 1, "batch": "array-9001", "written_by": "w", "at": "t"}',
        '{"expected_format": 1, "batch": "array-9001", "written_by": "w", "at": "t", '
        '"tasks": {"0": [["g"]]}}',
        '{"expected_format": 1, "batch": "array-9001", "written_by": "w", "at": "t", '
        '"tasks": {"0": [["g", 1]]}}',
        '{"expected_format": 1, "batch": "another", "written_by": "w", "at": "t", '
        '"tasks": null}',
    ],
)
def test_a_record_that_does_not_parse_is_refused(ds: Dataset, text: str) -> None:
    path = expected_record_path(ds.base_dir, BATCH)
    path.parent.mkdir(parents=True)
    _ = path.write_text(text, encoding="ascii")

    with pytest.raises(ValueError, match="expected-entries"):
        _ = read_expected_entries(ds.base_dir, BATCH)


@pytest.mark.parametrize("batch", ["direct", "Direct", "..", "a/b", ""])
def test_a_name_that_is_no_batch_is_refused(ds: Dataset, batch: str) -> None:
    with pytest.raises(ValueError, match="batch"):
        _ = write_expected_entries(ds.base_dir, batch, TASKS, written_by=WRITER)
    with pytest.raises(ValueError, match="batch"):
        _ = read_expected_entries(ds.base_dir, batch)


@pytest.mark.parametrize(
    "tasks",
    [
        {"0": [("g",)]},
        {"0": [("g", "s", "c", "x")]},
        {"0": [("g", "")]},
        {"0": [("g", "s", "")]},
        {"0": [("", "")]},
        {"0": [("", "", "cam")]},
    ],
)
def test_an_entry_that_is_no_entry_is_refused(
    ds: Dataset, tasks: dict[str, list[tuple[str, ...]]]
) -> None:
    with pytest.raises(ValueError, match="entr"):
        _ = write_expected_entries(ds.base_dir, BATCH, tasks, written_by=WRITER)

    assert not expected_record_path(ds.base_dir, BATCH).exists()


def test_the_record_is_not_a_rows_file_of_the_listing(ds: Dataset) -> None:
    _ = write_expected_entries(ds.base_dir, BATCH, TASKS, written_by=WRITER)

    refuse_uncommitted_rows(ds.base_dir, view=OS_VIEW)


def test_a_commit_of_tasks_ignores_the_record(ds: Dataset) -> None:
    _ = write_expected_entries(ds.base_dir, BATCH, TASKS, written_by=WRITER)
    for number, task in ((1, "0"), (2, "1")):
        _ = write_attempt(
            ds.base_dir,
            BATCH,
            execution_id(number),
            [key_append(INDEX_NAME, f"k{number}", run_id=f"r{number}")],
            task=task,
        )

    ran = commit_expecting(ds, 2)

    assert ran.outcome.status == "finished"
    assert ran.outcome.attempts == (execution_id(1), execution_id(2))
    refuse_uncommitted_rows(ds.base_dir)
    assert read_expected_entries(ds.base_dir, BATCH) is not None


def test_a_record_with_no_rows_file_names_no_attempt_and_no_task(ds: Dataset) -> None:
    _ = write_expected_entries(ds.base_dir, BATCH, TASKS, written_by=WRITER)

    ran = commit_expecting(ds, 2)

    assert ran.outcome.status == "failed"
    assert ran.outcome.reason == "tasks_missing"
    assert ran.outcome.missing_tasks == (0, 1)


def test_a_record_that_a_writer_cannot_see_is_read_after_its_name_is_taken(
    ds: Dataset,
) -> None:
    share = SimulatedShare(ds.base_dir)
    reader = share.host("reader")
    reader.faults.hidden_until_changed = True
    record = expected_record_path(ds.base_dir, BATCH)
    written = write_expected_entries(ds.base_dir, BATCH, TASKS, written_by=WRITER)
    written_unseen(share, record)

    with visibility_limit(1):
        found = write_expected_entries(
            ds.base_dir, BATCH, TASKS, written_by="a second writer", view=reader
        )

    assert found == written

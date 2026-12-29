"""One file per failure and per exclusion, so that writers never share a file.

A count and a set commute, so each fact is a file created once and never
rewritten. Two writers on two hosts then cannot lose each other's fact the way
two writers of one single file can, and a reader derives the record from the
files it lists. The single files that earlier releases wrote are read beside
the new ones and are never rewritten or removed by a read.
"""

from __future__ import annotations

import datetime
import json
import os
import subprocess
import sys
import threading
from collections.abc import Callable
from pathlib import Path

import pytest

from mosaic.core.pipeline.graph import FailureRecord, FileFailureStore
from mosaic.core.pipeline.graph.claims import (
    claims_root,
    entry_fact_directory,
    entry_record_path,
    exclusion_directory,
    exclusions_path,
    move_failure_records,
    step_fact_directory,
    step_record_path,
)
from mosaic.core.pipeline.graph.failures import QUARANTINE_AFTER, backoff_until
from mosaic.core.pipeline.markers import create_exclusive
from tests.helpers import (
    assert_tree_unchanged,
    file_digests,
    tree_snapshot,
    write_failure_fact,
    write_legacy_exclusions,
    write_legacy_failure,
)

ENTRY = ("speed-angvel__from__tracks", "0.2-abcdef0123", "g1", "seq_a")
OTHER_ENTRY = ("speed-angvel__from__tracks", "0.2-abcdef0123", "g1", "seq_b")
STEP = ("speed-angvel__from__tracks", "0.2-abcdef0123")

FIRST = datetime.datetime(2026, 3, 1, 12, 0, tzinfo=datetime.timezone.utc)
SECOND = FIRST + datetime.timedelta(minutes=5)
THIRD = FIRST + datetime.timedelta(minutes=9)


def _a_lagging_listing(directory: Path) -> frozenset[str]:
    """A listing that shows none of the files that other writers created."""
    _ = directory
    return frozenset()


def _names(directory: Path) -> list[str]:
    return sorted(path.name for path in directory.iterdir())


# --- what a failure writes ----------------------------------------------------


def test_a_failure_is_one_file_named_for_its_attempt_and_number(
    tmp_path: Path,
) -> None:
    store = FileFailureStore(tmp_path)

    _ = store.note_entry_failure(ENTRY, error="boom", execution_id="01ABC")
    _ = store.note_entry_failure(ENTRY, error="again", execution_id="01ABC")
    _ = store.note_entry_failure(ENTRY, error="elsewhere", execution_id="01DEF")

    directory = entry_fact_directory(tmp_path, ENTRY)
    assert _names(directory) == ["01ABC.1.json", "01ABC.2.json", "01DEF.1.json"]
    assert directory == entry_record_path(tmp_path, ENTRY).with_name("g1__seq_a.facts")
    fact = json.loads((directory / "01ABC.2.json").read_text())
    assert sorted(fact) == ["error", "execution_id", "failed_at"]
    assert fact["error"] == "again"
    assert fact["execution_id"] == "01ABC"
    assert datetime.datetime.fromisoformat(fact["failed_at"]).tzinfo is not None


def test_a_failure_rewrites_no_file_and_leaves_the_single_file_alone(
    tmp_path: Path,
) -> None:
    legacy = entry_record_path(tmp_path, ENTRY)
    write_legacy_failure(
        legacy, attempts=1, last_error="old", last_execution_id="01OLD"
    )
    before = legacy.read_bytes()
    store = FileFailureStore(tmp_path)

    _ = store.note_entry_failure(ENTRY, error="new", execution_id="01NEW")
    first = (entry_fact_directory(tmp_path, ENTRY) / "01NEW.1.json").read_bytes()
    _ = store.note_entry_failure(ENTRY, error="newer", execution_id="01NEW")

    assert legacy.read_bytes() == before
    assert (
        entry_fact_directory(tmp_path, ENTRY) / "01NEW.1.json"
    ).read_bytes() == first


def test_a_step_failure_is_a_file_under_its_own_folder(tmp_path: Path) -> None:
    store = FileFailureStore(tmp_path)

    _ = store.note_step_failure(STEP, error="boom", execution_id="01ABC")

    directory = step_fact_directory(tmp_path, STEP)
    assert directory == step_record_path(tmp_path, STEP).with_name(
        "0.2-abcdef0123.facts"
    )
    assert _names(directory) == ["01ABC.1.json"]
    assert store.step_record(STEP).attempts == 1


def test_a_step_failure_of_a_run_without_an_id_beside_its_single_file(
    tmp_path: Path,
) -> None:
    """The run id of a step that failed before it named a run is blank."""
    blank = (STEP[0], "")
    legacy = step_record_path(tmp_path, blank)
    assert legacy.name == ".json"
    write_legacy_failure(legacy, attempts=1, last_error="old")
    store = FileFailureStore(tmp_path)

    record = store.note_step_failure(
        blank, error="the step's own error", execution_id="01A"
    )

    directory = step_fact_directory(tmp_path, blank)
    assert directory != legacy
    assert directory.is_dir()
    assert legacy.is_file()
    assert record.attempts == 2
    assert record.last_error == "the step's own error"

    store.clear_step(blank)

    assert store.step_record(blank) == FailureRecord()
    assert not legacy.exists()
    assert _names(directory) == []


def test_a_step_failure_of_a_run_without_an_id_alone(tmp_path: Path) -> None:
    blank = (STEP[0], "")
    store = FileFailureStore(tmp_path)

    _ = store.note_step_failure(blank, error="boom", execution_id="01A")

    assert store.step_record(blank).attempts == 1
    assert not step_record_path(tmp_path, blank).exists()


def test_two_entries_whose_names_differ_by_a_json_suffix_stay_apart(
    tmp_path: Path,
) -> None:
    plain = (ENTRY[0], ENTRY[1], "g1", "a")
    suffixed = (ENTRY[0], ENTRY[1], "g1", "a.json")
    write_legacy_failure(entry_record_path(tmp_path, plain), attempts=1)
    write_legacy_failure(entry_record_path(tmp_path, suffixed), attempts=2)
    store = FileFailureStore(tmp_path)

    assert store.note_entry_failure(plain, error="x", execution_id="01A").attempts == 2
    assert (
        store.note_entry_failure(suffixed, error="y", execution_id="01A").attempts == 3
    )
    assert entry_fact_directory(tmp_path, plain) != entry_record_path(
        tmp_path, suffixed
    )
    assert entry_fact_directory(tmp_path, suffixed) != entry_record_path(
        tmp_path, plain
    )
    assert entry_fact_directory(tmp_path, plain) != entry_fact_directory(
        tmp_path, suffixed
    )

    store.clear_entry(plain)

    assert store.entry_record(plain) == FailureRecord()
    assert store.entry_record(suffixed).attempts == 3
    assert entry_record_path(tmp_path, suffixed).is_file()

    store.clear_entry(suffixed)

    assert store.entry_record(suffixed) == FailureRecord()
    assert not entry_record_path(tmp_path, suffixed).exists()


def test_an_attempt_id_with_a_dot_or_trailing_digits_keeps_its_stem_and_number(
    tmp_path: Path,
) -> None:
    store = FileFailureStore(tmp_path)

    for execution_id in ("01AAA.w1", "01AAA.7", "job42", "01AAA"):
        _ = store.note_entry_failure(
            ENTRY, error=execution_id, execution_id=execution_id
        )
    _ = store.note_entry_failure(ENTRY, error="job42 again", execution_id="job42")

    directory = entry_fact_directory(tmp_path, ENTRY)
    assert _names(directory) == [
        "01AAA.1.json",
        "01AAA.7.1.json",
        "01AAA.w1.1.json",
        "job42.1.json",
        "job42.2.json",
    ]
    record = store.entry_record(ENTRY)
    assert record.attempts == 5
    assert record.last_execution_id == "job42"
    assert record.last_error == "job42 again"


def test_a_failure_without_an_attempt_is_still_one_visible_file(
    tmp_path: Path,
) -> None:
    store = FileFailureStore(tmp_path)

    _ = store.note_entry_failure(ENTRY, error="boom")
    _ = store.note_entry_failure(ENTRY, error="boom")

    names = _names(entry_fact_directory(tmp_path, ENTRY))
    assert len(names) == 2
    assert all(not name.startswith(".") for name in names)
    assert store.entry_record(ENTRY).attempts == 2


# --- what the files say -------------------------------------------------------


def test_the_count_and_the_wait_follow_from_the_files_alone(tmp_path: Path) -> None:
    directory = entry_fact_directory(tmp_path, ENTRY)
    _ = write_failure_fact(directory, "01AAA", 1, failed_at=FIRST, error="first")
    _ = write_failure_fact(directory, "01BBB", 1, failed_at=SECOND, error="second")

    record = FileFailureStore(tmp_path).entry_record(ENTRY)

    assert record.attempts == 2
    assert record.last_error == "second"
    assert record.last_execution_id == "01BBB"
    assert record.not_before == backoff_until(2, now=SECOND)
    assert not record.quarantined


def test_the_latest_failure_is_the_latest_by_its_recorded_time(
    tmp_path: Path,
) -> None:
    """Neither the file name nor the listing order says which failure is latest."""
    directory = entry_fact_directory(tmp_path, ENTRY)
    # The name that sorts last holds the earliest time, and the name that sorts
    # first holds the latest.
    _ = write_failure_fact(directory, "01ZZZ", 9, failed_at=FIRST, error="earliest")
    _ = write_failure_fact(directory, "01AAA", 1, failed_at=THIRD, error="latest")
    _ = write_failure_fact(directory, "01MMM", 5, failed_at=SECOND, error="middle")

    record = FileFailureStore(tmp_path).entry_record(ENTRY)

    assert record.last_error == "latest"
    assert record.last_execution_id == "01AAA"
    assert record.not_before == backoff_until(3, now=THIRD)


def test_failures_at_one_instant_break_the_tie_by_attempt_and_number(
    tmp_path: Path,
) -> None:
    directory = entry_fact_directory(tmp_path, ENTRY)
    _ = write_failure_fact(directory, "01AAA", 2, failed_at=FIRST, error="a2")
    _ = write_failure_fact(directory, "01BBB", 1, failed_at=FIRST, error="b1")
    _ = write_failure_fact(directory, "01BBB", 2, failed_at=FIRST, error="b2")

    assert FileFailureStore(tmp_path).entry_record(ENTRY).last_error == "b2"


def test_enough_files_quarantine_an_entry(tmp_path: Path) -> None:
    directory = entry_fact_directory(tmp_path, ENTRY)
    for number in range(1, QUARANTINE_AFTER + 1):
        _ = write_failure_fact(directory, "01AAA", number, failed_at=FIRST)

    store = FileFailureStore(tmp_path)

    assert store.entry_record(ENTRY).quarantined
    assert store.quarantined_entries(ENTRY[0], ENTRY[1], [("g1", "seq_a")]) == {
        ("g1", "seq_a")
    }


def test_files_count_beside_a_single_file_of_an_earlier_release(
    tmp_path: Path,
) -> None:
    write_legacy_failure(
        entry_record_path(tmp_path, ENTRY),
        attempts=2,
        last_error="old",
        not_before="2026-01-01T00:00:00+00:00",
        last_execution_id="01OLD",
    )
    _ = write_failure_fact(
        entry_fact_directory(tmp_path, ENTRY), "01NEW", 1, failed_at=FIRST, error="new"
    )

    record = FileFailureStore(tmp_path).entry_record(ENTRY)

    assert record.attempts == 3
    assert record.quarantined, "two earlier failures and one new one reach the bound"
    assert record.last_error == "new"
    assert record.last_execution_id == "01NEW"
    assert record.not_before == backoff_until(3, now=FIRST)


def test_a_single_file_alone_reads_as_it_always_did(tmp_path: Path) -> None:
    write_legacy_failure(
        entry_record_path(tmp_path, ENTRY),
        attempts=1,
        last_error="old",
        not_before="2026-01-01T00:00:00+00:00",
        last_execution_id="01OLD",
    )

    record = FileFailureStore(tmp_path).entry_record(ENTRY)

    assert record == FailureRecord(
        attempts=1,
        last_error="old",
        not_before="2026-01-01T00:00:00+00:00",
        last_execution_id="01OLD",
        quarantined=False,
    )


def test_a_failure_after_a_single_file_counts_once_more(tmp_path: Path) -> None:
    legacy = entry_record_path(tmp_path, ENTRY)
    write_legacy_failure(legacy, attempts=2, last_error="old")

    record = FileFailureStore(tmp_path).note_entry_failure(
        ENTRY, error="new", execution_id="01NEW"
    )

    assert record.attempts == 3
    assert record.quarantined
    assert legacy.exists(), "a write does not migrate the single file"


def test_a_file_that_is_not_a_whole_fact_counts_for_nothing(tmp_path: Path) -> None:
    """An undercount costs an attempt. An overcount would quarantine an entry."""
    directory = entry_fact_directory(tmp_path, ENTRY)
    _ = write_failure_fact(directory, "01AAA", 1, failed_at=FIRST, error="whole")
    _ = (directory / "01AAA.2.json").write_text("", encoding="utf-8")
    _ = (directory / "01AAA.3.json").write_text('{"error": "cut', encoding="utf-8")
    _ = (directory / "01AAA.4.json").write_text(
        '{"error": "no time"}', encoding="utf-8"
    )
    _ = (directory / "notes.txt").write_text("not a fact", encoding="utf-8")
    _ = (directory / ".01AAA.5.json-1-ab.tmp").write_text("{", encoding="utf-8")

    record = FileFailureStore(tmp_path).entry_record(ENTRY)

    assert record.attempts == 1
    assert record.last_error == "whole"


def test_a_number_taken_by_an_unreadable_file_is_not_reused(tmp_path: Path) -> None:
    directory = entry_fact_directory(tmp_path, ENTRY)
    directory.mkdir(parents=True)
    _ = (directory / "01AAA.1.json").write_text("", encoding="utf-8")

    _ = FileFailureStore(tmp_path).note_entry_failure(
        ENTRY, error="boom", execution_id="01AAA"
    )

    assert _names(directory) == ["01AAA.1.json", "01AAA.2.json"]
    assert (directory / "01AAA.1.json").read_text() == ""


def test_a_read_writes_nothing_and_migrates_nothing(tmp_path: Path) -> None:
    write_legacy_failure(entry_record_path(tmp_path, ENTRY), attempts=1)
    write_legacy_failure(step_record_path(tmp_path, STEP), attempts=1)
    _ = write_failure_fact(
        entry_fact_directory(tmp_path, OTHER_ENTRY), "01AAA", 1, failed_at=FIRST
    )
    write_legacy_exclusions(
        exclusions_path(tmp_path, "req-a"), "req-a", {"templates": [("g1", "seq_a")]}
    )
    FileFailureStore(tmp_path).exclude(
        "req-a", "templates", [("g1", "seq_b")], execution_id="01AAA"
    )
    before = tree_snapshot(tmp_path)
    store = FileFailureStore(tmp_path)

    _ = store.entry_record(ENTRY)
    _ = store.entry_record(OTHER_ENTRY)
    _ = store.step_record(STEP)
    _ = store.quarantined_entries(ENTRY[0], ENTRY[1], [("g1", "seq_a")])
    _ = store.waiting_entries(ENTRY[0], ENTRY[1], [("g1", "seq_b")])
    _ = store.exclusions("req-a")
    _ = store.exclusions("never-seen")

    assert_tree_unchanged(tmp_path, before)
    assert not entry_fact_directory(tmp_path, ENTRY).exists()


# --- two writers ---------------------------------------------------------------


def test_two_writers_that_pick_one_number_both_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A listing that lags names the number that another writer already took."""
    store = FileFailureStore(tmp_path)
    _ = store.note_entry_failure(ENTRY, error="first", execution_id="01AAA")
    with monkeypatch.context() as lagging:
        lagging.setattr(
            "mosaic.core.pipeline.graph.claims._listed_names", _a_lagging_listing
        )
        _ = store.note_entry_failure(ENTRY, error="second", execution_id="01AAA")

    directory = entry_fact_directory(tmp_path, ENTRY)
    assert _names(directory) == ["01AAA.1.json", "01AAA.2.json"]
    assert json.loads((directory / "01AAA.1.json").read_text())["error"] == "first"
    assert store.entry_record(ENTRY).attempts == 2


def test_failures_from_threads_are_all_counted(tmp_path: Path) -> None:
    writers, each = 8, 6
    start = threading.Barrier(writers)
    errors: list[BaseException] = []

    def write() -> None:
        store = FileFailureStore(tmp_path)
        try:
            _ = start.wait()
            for _ in range(each):
                _ = store.note_entry_failure(ENTRY, error="x", execution_id="01SAME")
        except BaseException as error:
            errors.append(error)

    threads = [threading.Thread(target=write) for _ in range(writers)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert errors == []
    expected = [f"01SAME.{number}.json" for number in range(1, writers * each + 1)]
    assert sorted(_names(entry_fact_directory(tmp_path, ENTRY))) == sorted(expected)
    assert FileFailureStore(tmp_path).entry_record(ENTRY).attempts == writers * each


_WRITER = """
import pathlib, sys, time
from mosaic.core.pipeline.graph.claims import FileFailureStore

root, gate, count = sys.argv[1], pathlib.Path(sys.argv[2]), int(sys.argv[3])
key = ("speed-angvel__from__tracks", "0.2-abcdef0123", "g1", "seq_a")
store = FileFailureStore(root)
while not gate.exists():
    time.sleep(0.001)
for _ in range(count):
    store.note_entry_failure(key, error="x", execution_id="01SAME")
"""


def test_failures_from_two_processes_are_all_counted(tmp_path: Path) -> None:
    root = tmp_path / "dataset"
    root.mkdir()
    gate = tmp_path / "go"
    each = 15
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    processes = [
        subprocess.Popen(
            [sys.executable, "-c", _WRITER, str(root), str(gate), str(each)],
            env=environment,
        )
        for _ in range(2)
    ]
    gate.touch()
    codes = [process.wait(timeout=120) for process in processes]

    assert codes == [0, 0]
    expected = [f"01SAME.{number}.json" for number in range(1, 2 * each + 1)]
    assert _names(entry_fact_directory(root, ENTRY)) == sorted(expected)
    assert FileFailureStore(root).entry_record(ENTRY).attempts == 2 * each


# --- clearing -------------------------------------------------------------------


def test_clearing_removes_every_file_of_a_record_and_no_other(
    tmp_path: Path,
) -> None:
    store = FileFailureStore(tmp_path)
    write_legacy_failure(entry_record_path(tmp_path, ENTRY), attempts=1)
    _ = store.note_entry_failure(ENTRY, error="a", execution_id="01AAA")
    _ = store.note_entry_failure(ENTRY, error="b", execution_id="01BBB")
    _ = store.note_entry_failure(OTHER_ENTRY, error="c", execution_id="01AAA")
    _ = store.note_step_failure(STEP, error="d", execution_id="01AAA")

    store.clear_entry(ENTRY)

    assert store.entry_record(ENTRY) == FailureRecord()
    assert not entry_record_path(tmp_path, ENTRY).exists()
    assert _names(entry_fact_directory(tmp_path, ENTRY)) == []
    assert store.entry_record(OTHER_ENTRY).attempts == 1
    assert store.step_record(STEP).attempts == 1

    store.clear_step(STEP)

    assert store.step_record(STEP) == FailureRecord()
    assert _names(step_fact_directory(tmp_path, STEP)) == []


def test_clearing_what_never_failed_does_nothing(tmp_path: Path) -> None:
    store = FileFailureStore(tmp_path)

    store.clear_entry(ENTRY)
    store.clear_step(STEP)

    assert store.entry_record(ENTRY) == FailureRecord()


def test_a_failure_written_during_a_clear_survives_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A real second writer runs after the clear listed the files, before it removed."""
    store = FileFailureStore(tmp_path)
    _ = store.note_entry_failure(ENTRY, error="before", execution_id="01OLD")
    _ = store.note_entry_failure(ENTRY, error="before too", execution_id="01OLD")
    directory = entry_fact_directory(tmp_path, ENTRY)
    unlink = Path.unlink
    arrived: list[Path] = []

    def unlink_after_a_writer(path: Path, missing_ok: bool = False) -> None:
        if path.parent == directory and not arrived:
            arrived.append(path)
            _ = FileFailureStore(tmp_path).note_entry_failure(
                ENTRY, error="during", execution_id="01NEW"
            )
        unlink(path, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", unlink_after_a_writer)

    store.clear_entry(ENTRY)

    monkeypatch.undo()
    assert arrived, "the clear removed at least one listed file"
    record = store.entry_record(ENTRY)
    assert record.attempts == 1
    assert record.last_error == "during"
    assert _names(directory) == ["01NEW.1.json"]


def test_writers_and_clears_in_turn_lose_no_write_and_raise_nothing(
    tmp_path: Path,
) -> None:
    store = FileFailureStore(tmp_path)
    stop = threading.Event()
    errors: list[BaseException] = []

    def clear() -> None:
        try:
            while not stop.is_set():
                store.clear_entry(ENTRY)
        except BaseException as error:
            errors.append(error)

    clearer = threading.Thread(target=clear)
    clearer.start()
    try:
        for _ in range(150):
            _ = store.note_entry_failure(ENTRY, error="x", execution_id="01SAME")
    finally:
        stop.set()
        clearer.join()

    assert errors == []
    _ = store.note_entry_failure(ENTRY, error="last", execution_id="01SAME")
    assert store.entry_record(ENTRY).attempts >= 1


# --- exclusions -------------------------------------------------------------------


def test_an_exclusion_is_one_file_of_a_request_step_and_attempt(
    tmp_path: Path,
) -> None:
    store = FileFailureStore(tmp_path)

    store.exclude(
        "req-a", "templates", [("g1", "seq_b"), ("g1", "seq_a")], execution_id="01AAA"
    )

    directory = exclusion_directory(tmp_path, "req-a")
    assert directory == claims_root(tmp_path) / "exclusions" / "req-a"
    assert _names(directory) == ["templates.01AAA.json"]
    fact = json.loads((directory / "templates.01AAA.json").read_text())
    assert sorted(fact) == ["entries", "execution_id", "step_id"]
    assert fact["step_id"] == "templates"
    assert fact["execution_id"] == "01AAA"
    assert fact["entries"] == [["g1", "seq_a"], ["g1", "seq_b"]]
    assert not exclusions_path(tmp_path, "req-a").exists()


def test_a_second_exclusion_of_one_attempt_and_step_takes_the_next_number(
    tmp_path: Path,
) -> None:
    store = FileFailureStore(tmp_path)

    store.exclude("req-a", "templates", [("g1", "seq_a")], execution_id="01AAA")
    store.exclude("req-a", "templates", [("g1", "seq_b")], execution_id="01AAA")
    store.exclude("req-a", "templates", [("g1", "seq_c")], execution_id="01AAA")
    store.exclude("req-a", "scaler", [("g1", "seq_d")], execution_id="01AAA")

    assert _names(exclusion_directory(tmp_path, "req-a")) == [
        "scaler.01AAA.json",
        "templates.01AAA.1.json",
        "templates.01AAA.2.json",
        "templates.01AAA.json",
    ]
    held = store.exclusions("req-a")
    assert held.entries == frozenset(
        {("g1", "seq_a"), ("g1", "seq_b"), ("g1", "seq_c"), ("g1", "seq_d")}
    )
    assert held.by_step["templates"] == [
        ("g1", "seq_a"),
        ("g1", "seq_b"),
        ("g1", "seq_c"),
    ]
    assert held.request_id == "req-a"


def test_a_resumed_process_excluding_again_adds_a_file_and_loses_nothing(
    tmp_path: Path,
) -> None:
    FileFailureStore(tmp_path).exclude(
        "req-a", "templates", [("g1", "seq_a")], execution_id="01AAA"
    )

    resumed = FileFailureStore(tmp_path)
    resumed.exclude(
        "req-a", "templates", [("g1", "seq_a"), ("g1", "seq_b")], execution_id="01AAA"
    )

    assert _names(exclusion_directory(tmp_path, "req-a")) == [
        "templates.01AAA.1.json",
        "templates.01AAA.json",
    ]
    assert resumed.exclusions("req-a").by_step == {
        "templates": [("g1", "seq_a"), ("g1", "seq_b")]
    }


def test_exclusions_of_other_attempts_and_steps_are_a_union(tmp_path: Path) -> None:
    store = FileFailureStore(tmp_path)

    store.exclude("req-a", "templates", [("g1", "seq_a")], execution_id="01AAA")
    store.exclude("req-a", "templates", [("g1", "seq_b")], execution_id="01BBB")
    store.exclude("req-a", "step.with.dots", [("g1", "seq_c")], execution_id="01AAA")

    held = store.exclusions("req-a")
    assert held.by_step == {
        "templates": [("g1", "seq_a"), ("g1", "seq_b")],
        "step.with.dots": [("g1", "seq_c")],
    }
    assert store.exclusions("req-b").entries == frozenset()


def test_files_join_a_single_exclusions_file_of_an_earlier_release(
    tmp_path: Path,
) -> None:
    legacy = exclusions_path(tmp_path, "req-a")
    write_legacy_exclusions(legacy, "req-a", {"templates": [("g1", "seq_a")]})
    before = legacy.read_bytes()
    store = FileFailureStore(tmp_path)

    store.exclude("req-a", "templates", [("g1", "seq_b")], execution_id="01AAA")
    store.exclude("req-a", "scaler", [("g1", "seq_c")], execution_id="01AAA")

    held = store.exclusions("req-a")
    assert held.by_step == {
        "templates": [("g1", "seq_a"), ("g1", "seq_b")],
        "scaler": [("g1", "seq_c")],
    }
    assert legacy.read_bytes() == before, "a write does not migrate the single file"


def test_an_exclusion_file_that_is_not_whole_excludes_nothing(tmp_path: Path) -> None:
    store = FileFailureStore(tmp_path)
    store.exclude("req-a", "templates", [("g1", "seq_a")], execution_id="01AAA")
    directory = exclusion_directory(tmp_path, "req-a")
    _ = (directory / "templates.01BBB.json").write_text("", encoding="utf-8")
    _ = (directory / "templates.01CCC.json").write_text(
        '{"step_id": "tem', encoding="utf-8"
    )

    assert store.exclusions("req-a").entries == frozenset({("g1", "seq_a")})


def test_an_exclusion_without_an_attempt_is_one_visible_file(tmp_path: Path) -> None:
    store = FileFailureStore(tmp_path)

    store.exclude("req-a", "templates", [("g1", "seq_a")])
    store.exclude("req-a", "templates", [("g1", "seq_b")])

    names = _names(exclusion_directory(tmp_path, "req-a"))
    assert len(names) == 2
    assert all(not name.startswith(".") for name in names)
    assert store.exclusions("req-a").entries == frozenset(
        {("g1", "seq_a"), ("g1", "seq_b")}
    )


def test_two_excluders_of_one_attempt_both_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = FileFailureStore(tmp_path)
    store.exclude("req-a", "templates", [("g1", "seq_a")], execution_id="01AAA")
    with monkeypatch.context() as lagging:
        lagging.setattr(
            "mosaic.core.pipeline.graph.claims._listed_names", _a_lagging_listing
        )
        store.exclude("req-a", "templates", [("g1", "seq_b")], execution_id="01AAA")

    assert _names(exclusion_directory(tmp_path, "req-a")) == [
        "templates.01AAA.1.json",
        "templates.01AAA.json",
    ]
    assert store.exclusions("req-a").entries == frozenset(
        {("g1", "seq_a"), ("g1", "seq_b")}
    )


# --- moving the records of a run to another run id ------------------------------

STORAGE = ENTRY[0]
OLD_RUN = ENTRY[1]
NEW_RUN = "0.2-9876543210"
NEW_ENTRY = (STORAGE, NEW_RUN, "g1", "seq_a")
NEW_OTHER_ENTRY = (STORAGE, NEW_RUN, "g1", "seq_b")
NEW_STEP = (STORAGE, NEW_RUN)


def _move(root: Path) -> None:
    move_failure_records(root, STORAGE, OLD_RUN, NEW_RUN)


def _run_folder(root: Path, run_id: str) -> Path:
    return entry_record_path(root, (STORAGE, run_id, "g1", "seq_a")).parent


def test_moved_records_read_as_before_under_the_new_run_id(tmp_path: Path) -> None:
    store = FileFailureStore(tmp_path)
    _ = store.note_entry_failure(ENTRY, error="first", execution_id="01AAA")
    _ = store.note_entry_failure(ENTRY, error="last", execution_id="01BBB")
    write_legacy_failure(
        entry_record_path(tmp_path, OTHER_ENTRY), attempts=2, last_error="old"
    )
    _ = store.note_step_failure(STEP, error="step", execution_id="01AAA")
    entry = store.entry_record(ENTRY)
    other = store.entry_record(OTHER_ENTRY)
    step = store.step_record(STEP)

    _move(tmp_path)

    assert store.entry_record(NEW_ENTRY) == entry
    assert store.entry_record(NEW_OTHER_ENTRY) == other
    assert store.step_record(NEW_STEP) == step
    assert store.entry_record(ENTRY) == FailureRecord()
    assert store.entry_record(OTHER_ENTRY) == FailureRecord()
    assert store.step_record(STEP) == FailureRecord()
    assert not _run_folder(tmp_path, OLD_RUN).exists()
    assert not step_fact_directory(tmp_path, STEP).exists()
    assert not step_record_path(tmp_path, STEP).exists()


def test_moved_failures_add_up_with_those_under_the_new_run_id(
    tmp_path: Path,
) -> None:
    pairs = [
        (
            entry_fact_directory(tmp_path, ENTRY),
            entry_fact_directory(tmp_path, NEW_ENTRY),
        ),
        (step_fact_directory(tmp_path, STEP), step_fact_directory(tmp_path, NEW_STEP)),
    ]
    for old, new in pairs:
        _ = write_failure_fact(old, "01AAA", 1, failed_at=FIRST, error="old 1")
        _ = write_failure_fact(old, "01AAA", 2, failed_at=SECOND, error="old 2")
        _ = write_failure_fact(new, "01AAA", 1, failed_at=THIRD, error="new 1")

    _move(tmp_path)

    for old, new in pairs:
        assert _names(new) == ["01AAA.1.json", "01AAA.2.json", "01AAA.3.json"]
        errors = sorted(
            json.loads((new / name).read_text())["error"] for name in _names(new)
        )
        assert errors == ["new 1", "old 1", "old 2"]
        assert not old.exists()
    store = FileFailureStore(tmp_path)
    assert store.entry_record(NEW_ENTRY).attempts == 3
    assert store.entry_record(NEW_ENTRY).last_error == "new 1"
    assert store.step_record(NEW_STEP).attempts == 3


def test_a_moved_file_without_a_number_stays_when_its_name_is_taken(
    tmp_path: Path,
) -> None:
    old = entry_fact_directory(tmp_path, ENTRY)
    new = entry_fact_directory(tmp_path, NEW_ENTRY)
    old.mkdir(parents=True)
    new.mkdir(parents=True)
    _ = (old / "taken.json").write_text("old", encoding="utf-8")
    _ = (old / "free.json").write_text("free", encoding="utf-8")
    _ = (new / "taken.json").write_text("new", encoding="utf-8")

    _move(tmp_path)

    assert _names(old) == ["taken.json"]
    assert (old / "taken.json").read_text() == "old"
    assert _names(new) == ["free.json", "taken.json"]
    assert (new / "taken.json").read_text() == "new"


@pytest.mark.parametrize(
    ("old_attempts", "new_attempts", "kept"),
    [(2, 1, "old"), (1, 2, "new"), (2, 2, "new"), (1, 0, "old")],
)
def test_of_two_single_files_the_one_with_more_attempts_stays(
    tmp_path: Path, old_attempts: int, new_attempts: int, kept: str
) -> None:
    """A file that does not read counts zero attempts, the last case."""
    pairs = [
        (entry_record_path(tmp_path, ENTRY), entry_record_path(tmp_path, NEW_ENTRY)),
        (step_record_path(tmp_path, STEP), step_record_path(tmp_path, NEW_STEP)),
    ]
    for old, new in pairs:
        write_legacy_failure(old, attempts=old_attempts, last_error="old")
        write_legacy_failure(new, attempts=new_attempts, last_error="new")
        if new_attempts == 0:
            _ = new.write_text('{"attempts": ', encoding="utf-8")

    _move(tmp_path)

    store = FileFailureStore(tmp_path)
    for record in (store.entry_record(NEW_ENTRY), store.step_record(NEW_STEP)):
        assert record.last_error == kept
        assert record.attempts == max(old_attempts, new_attempts)
    assert not any(old.exists() for old, _ in pairs)


def _records_under_both_ids(root: Path) -> None:
    # The entry's single file under the old id wins and the step's one loses, so
    # a move both renames and removes a single file.
    for old, new, old_attempts, new_attempts in (
        (entry_record_path(root, ENTRY), entry_record_path(root, NEW_ENTRY), 2, 1),
        (step_record_path(root, STEP), step_record_path(root, NEW_STEP), 1, 2),
    ):
        write_legacy_failure(old, attempts=old_attempts, last_error="old")
        write_legacy_failure(new, attempts=new_attempts, last_error="new")
    for folder in (
        entry_fact_directory(root, ENTRY),
        entry_fact_directory(root, NEW_ENTRY),
        step_fact_directory(root, STEP),
        step_fact_directory(root, NEW_STEP),
    ):
        _ = write_failure_fact(folder, "01AAA", 1, failed_at=FIRST)
        _ = write_failure_fact(folder, "01AAA", 2, failed_at=SECOND)
    write_legacy_failure(entry_record_path(root, OTHER_ENTRY), attempts=1)


class _Stopped(Exception):
    """The pass ended in the middle of a move."""


def test_a_stop_after_any_rename_or_removal_and_a_second_call_count_each_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    done = 0
    allowed = 0
    real_rename, real_replace = Path.rename, Path.replace
    real_unlink, real_rmdir = Path.unlink, Path.rmdir

    def step() -> None:
        nonlocal done
        if done == allowed:
            raise _Stopped
        done += 1

    def rename(source: Path, target: Path) -> Path:
        step()
        return real_rename(source, target)

    def replace(source: Path, target: Path) -> Path:
        step()
        return real_replace(source, target)

    def unlink(path: Path, missing_ok: bool = False) -> None:
        step()
        real_unlink(path, missing_ok)

    def rmdir(path: Path) -> None:
        step()
        real_rmdir(path)

    stops = 0
    while True:
        root = tmp_path / str(allowed)
        _records_under_both_ids(root)
        done = 0
        stopped = False
        with monkeypatch.context() as patched:
            patched.setattr(Path, "rename", rename)
            patched.setattr(Path, "replace", replace)
            patched.setattr(Path, "unlink", unlink)
            patched.setattr(Path, "rmdir", rmdir)
            try:
                _move(root)
            except _Stopped:
                stopped = True

        _move(root)

        store = FileFailureStore(root)
        assert store.entry_record(NEW_ENTRY).attempts == 6, allowed
        assert store.step_record(NEW_STEP).attempts == 6, allowed
        assert store.entry_record(NEW_OTHER_ENTRY).attempts == 1, allowed
        assert not _run_folder(root, OLD_RUN).exists(), allowed
        assert not step_fact_directory(root, STEP).exists(), allowed
        assert not step_record_path(root, STEP).exists(), allowed
        if not stopped:
            break
        stops += 1
        allowed += 1
    # Seven files and three folders are renamed or removed.
    assert stops == 10


def test_a_move_leaves_other_storages_and_the_exclusions_alone(
    tmp_path: Path,
) -> None:
    store = FileFailureStore(tmp_path)
    other_entry = ("other__from__tracks", OLD_RUN, "g1", "seq_a")
    other_step = ("other__from__tracks", OLD_RUN)
    _ = store.note_entry_failure(other_entry, error="x", execution_id="01AAA")
    _ = store.note_step_failure(other_step, error="x", execution_id="01AAA")
    write_legacy_failure(entry_record_path(tmp_path, other_entry), attempts=1)
    store.exclude("req-a", "step", [("g1", "seq_a")], execution_id="01AAA")
    _ = store.note_entry_failure(ENTRY, error="mine", execution_id="01AAA")
    untouched = [
        path
        for path in file_digests(tmp_path)
        if OLD_RUN not in path or "other__from__tracks" in path
    ]
    before = file_digests(tmp_path)

    _move(tmp_path)

    after = file_digests(tmp_path)
    assert len(untouched) == 4
    assert {path: after.get(path) for path in untouched} == {
        path: before[path] for path in untouched
    }
    assert store.entry_record(NEW_ENTRY).attempts == 1


def test_a_move_of_a_run_without_records_changes_nothing(tmp_path: Path) -> None:
    _ = FileFailureStore(tmp_path).note_entry_failure(
        NEW_ENTRY, error="x", execution_id="01AAA"
    )
    before = tree_snapshot(tmp_path)

    _move(tmp_path)
    move_failure_records(tmp_path, "never-run", OLD_RUN, NEW_RUN)

    assert_tree_unchanged(tmp_path, before)


def test_a_move_of_a_run_to_its_own_id_changes_nothing(tmp_path: Path) -> None:
    _records_under_both_ids(tmp_path)
    before = tree_snapshot(tmp_path)

    move_failure_records(tmp_path, STORAGE, OLD_RUN, OLD_RUN)

    assert_tree_unchanged(tmp_path, before)


def test_a_folder_that_is_not_empty_stays_after_a_move(tmp_path: Path) -> None:
    store = FileFailureStore(tmp_path)
    _ = store.note_entry_failure(ENTRY, error="x", execution_id="01AAA")
    folder = entry_fact_directory(tmp_path, ENTRY)
    in_flight = folder / ".01AAA.2.json-1-ab.tmp"
    _ = in_flight.write_text("{", encoding="utf-8")

    _move(tmp_path)

    assert _names(folder) == [in_flight.name]
    assert store.entry_record(NEW_ENTRY).attempts == 1


@pytest.mark.parametrize("call", ["iterdir", "read_bytes", "rename"])
def test_a_move_raises_where_a_record_cannot_be_read_or_moved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, call: str
) -> None:
    """The caller drops its own note of the move when the call returns."""
    _records_under_both_ids(tmp_path)

    def refused(path: Path, *args: object) -> None:
        _ = args
        raise PermissionError(f"refused: {path}")

    with monkeypatch.context() as patched:
        patched.setattr(Path, call, refused)
        with pytest.raises(PermissionError):
            _move(tmp_path)

    _move(tmp_path)

    store = FileFailureStore(tmp_path)
    assert store.entry_record(NEW_ENTRY).attempts == 6
    assert store.step_record(NEW_STEP).attempts == 6


@pytest.mark.parametrize("call", ["read_bytes", "replace", "unlink", "rename"])
def test_a_record_cleared_before_the_move_reaches_it_counts_as_handled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, call: str
) -> None:
    """A step clears its records after it has released the dataset lock."""
    _records_under_both_ids(tmp_path)
    store = FileFailureStore(tmp_path)
    real: Callable[..., object] = getattr(Path, call)
    cleared = False

    def cleared_first(path: Path, *args: object, **kwargs: object) -> object:
        nonlocal cleared
        if not cleared:
            cleared = True
            store.clear_entry(ENTRY)
            store.clear_entry(OTHER_ENTRY)
            store.clear_step(STEP)
        return real(path, *args, **kwargs)

    with monkeypatch.context() as patched:
        patched.setattr(Path, call, cleared_first)
        _move(tmp_path)

    assert cleared
    assert store.entry_record(ENTRY) == FailureRecord()
    assert store.entry_record(OTHER_ENTRY) == FailureRecord()
    assert store.step_record(STEP) == FailureRecord()
    # The two files and the single file that the new id had of its own stay.
    assert store.entry_record(NEW_ENTRY).attempts >= 3


def test_a_failure_is_written_when_its_folder_is_removed_under_the_writer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A move removes a folder between its creation and the creation of a file."""
    calls: list[Path] = []

    def removed_once(path: Path, text: str) -> bool:
        calls.append(path)
        if len(calls) == 1:
            raise FileNotFoundError(path)
        return create_exclusive(path, text)

    monkeypatch.setattr(
        "mosaic.core.pipeline.graph.claims.create_exclusive", removed_once
    )

    record = FileFailureStore(tmp_path).note_entry_failure(
        ENTRY, error="x", execution_id="01AAA"
    )

    assert record.attempts == 1
    assert _names(entry_fact_directory(tmp_path, ENTRY)) == ["01AAA.1.json"]

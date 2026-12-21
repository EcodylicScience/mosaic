"""The visibility limit, the wait for a file another host wrote, and the file view.

The cases cover the limit's default, its override by the environment and by a
context, its refusal of a value that is not a duration, the backoff of a wait, the
limit restarting when a newer record becomes visible, the directory refresh
before each retry, and the operating system view of the files.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path

import pytest

from mosaic.core.pipeline.visibility import (
    VISIBILITY_LIMIT_VARIABLE,
    FileStat,
    Judgement,
    Observation,
    OsView,
    SharedView,
    backoff_seconds,
    settled_outcomes,
    visibility_limit,
    visibility_limit_seconds,
    wait_until,
)
from tests.helpers import SimulatedShare, SteppedClock

LIMIT = 100.0


@pytest.fixture(autouse=True)
def _no_limit_in_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(VISIBILITY_LIMIT_VARIABLE, raising=False)


def test_the_limit_is_1800_seconds_by_default() -> None:
    assert VISIBILITY_LIMIT_VARIABLE == "MOSAIC_VISIBILITY_LIMIT_SECONDS"
    assert visibility_limit_seconds() == 1800.0


@pytest.mark.parametrize(
    ("text", "seconds"), [("30", 30.0), ("0", 0.0), ("12.5", 12.5), (" 7 ", 7.0)]
)
def test_the_environment_overrides_the_limit(
    monkeypatch: pytest.MonkeyPatch, text: str, seconds: float
) -> None:
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, text)

    assert visibility_limit_seconds() == seconds


def test_the_limit_is_read_again_at_every_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, "5")
    first = visibility_limit_seconds()
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, "9")

    assert (first, visibility_limit_seconds()) == (5.0, 9.0)


@pytest.mark.parametrize("text", ["", "soon", "-1", "nan", "inf", "1e999", "5 s"])
def test_a_value_that_is_not_a_non_negative_number_names_the_variable(
    monkeypatch: pytest.MonkeyPatch, text: str
) -> None:
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, text)

    with pytest.raises(ValueError, match=VISIBILITY_LIMIT_VARIABLE):
        visibility_limit_seconds()


def test_a_context_overrides_the_environment_and_restores_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, "40")

    with visibility_limit(0):
        inside = visibility_limit_seconds()
        with visibility_limit(7.5):
            nested = visibility_limit_seconds()
        after_nested = visibility_limit_seconds()

    assert (inside, nested, after_nested) == (0.0, 7.5, 0.0)
    assert visibility_limit_seconds() == 40.0


def test_a_context_overrides_an_invalid_environment_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, "soon")

    with visibility_limit(3):
        assert visibility_limit_seconds() == 3.0


@pytest.mark.parametrize("seconds", [-1.0, float("nan"), float("inf")])
def test_a_context_refuses_a_value_that_is_not_a_duration(seconds: float) -> None:
    with pytest.raises(ValueError, match="seconds"):
        with visibility_limit(seconds):
            pass


def test_a_context_does_not_reach_another_thread() -> None:
    seen: list[float] = []

    def read() -> None:
        seen.append(visibility_limit_seconds())

    with visibility_limit(0):
        thread = threading.Thread(target=read)
        thread.start()
        thread.join()

    assert seen == [1800.0]


def test_the_backoff_doubles_from_one_second_to_a_cap_of_thirty() -> None:
    assert [backoff_seconds(attempt) for attempt in range(9)] == [
        1.0,
        2.0,
        4.0,
        8.0,
        16.0,
        30.0,
        30.0,
        30.0,
        30.0,
    ]


def _never(counter: list[int]) -> Observation[int]:
    counter.append(1)
    return Observation(value=len(counter), done=False)


def test_a_wait_sleeps_by_the_backoff_and_ends_at_the_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, str(LIMIT))
    clock = SteppedClock()
    calls: list[int] = []

    last = wait_until(
        lambda: _never(calls),
        what="a record",
        progress=None,
        directories=(),
        clock=clock,
        sleep=clock.sleep,
    )

    assert clock.sleeps == [1.0, 2.0, 4.0, 8.0, 16.0, 30.0, 30.0, 9.0]
    assert clock.now == LIMIT
    assert not last.done
    assert last.value == len(calls) == len(clock.sleeps) + 1


def test_a_wait_that_is_satisfied_returns_without_sleeping() -> None:
    clock = SteppedClock()

    found = wait_until(
        lambda: Observation(value="here", done=True),
        what="a record",
        progress=None,
        directories=(Path("unused"),),
        clock=clock,
        sleep=clock.sleep,
    )

    assert found == Observation(value="here", done=True)
    assert clock.sleeps == []


def test_a_wait_returns_the_observation_that_satisfies_it() -> None:
    clock = SteppedClock()
    calls: list[int] = []

    def observe() -> Observation[int]:
        calls.append(1)
        return Observation(value=len(calls), done=len(calls) == 3)

    found = wait_until(
        observe,
        what="a record",
        progress=None,
        directories=(),
        clock=clock,
        sleep=clock.sleep,
    )

    assert found == Observation(value=3, done=True)
    assert clock.sleeps == [1.0, 2.0]


def test_a_limit_of_zero_observes_once_and_does_not_wait() -> None:
    clock = SteppedClock()
    calls: list[int] = []

    with visibility_limit(0):
        last = wait_until(
            lambda: _never(calls),
            what="a record",
            progress=None,
            directories=(),
            clock=clock,
            sleep=clock.sleep,
        )

    assert (last.value, clock.sleeps) == (1, [])


def test_the_limit_restarts_when_a_newer_record_becomes_visible(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, "10")
    clock = SteppedClock()

    wait_until(
        lambda: Observation(value=None, done=False),
        what="a current index",
        progress=lambda: 1 if clock.now >= 7.0 else 0,
        directories=(),
        clock=clock,
        sleep=clock.sleep,
    )

    assert clock.now == 17.0


def test_the_limit_restarts_once_for_each_newer_record(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, "10")
    clock = SteppedClock()

    wait_until(
        lambda: Observation(value=None, done=False),
        what="a current index",
        progress=lambda: min(int(clock.now // 7), 2),
        directories=(),
        clock=clock,
        sleep=clock.sleep,
    )

    assert clock.now == 24.0


def test_a_record_that_is_not_newer_does_not_restart_the_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, "10")
    clock = SteppedClock()

    wait_until(
        lambda: Observation(value=None, done=False),
        what="a current index",
        progress=lambda: 4,
        directories=(),
        clock=clock,
        sleep=clock.sleep,
    )

    assert clock.now == 10.0


def test_the_backoff_starts_again_when_a_newer_record_becomes_visible(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, "10")
    clock = SteppedClock()

    wait_until(
        lambda: Observation(value=None, done=False),
        what="a current index",
        progress=lambda: 1 if clock.now >= 3.0 else 0,
        directories=(),
        clock=clock,
        sleep=clock.sleep,
    )

    assert clock.sleeps == [1.0, 2.0, 1.0, 2.0, 4.0, 3.0]


def test_a_wait_does_not_end_before_the_time_not_before_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, "10")
    clock = SteppedClock()

    wait_until(
        lambda: Observation(value=None, done=False),
        what="a late file",
        progress=None,
        directories=(),
        not_before=lambda: 25.0,
        clock=clock,
        sleep=clock.sleep,
    )

    assert clock.now == 25.0


def test_a_time_not_before_that_has_passed_leaves_the_limit_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, "10")
    clock = SteppedClock()

    wait_until(
        lambda: Observation(value=None, done=False),
        what="a late file",
        progress=None,
        directories=(),
        not_before=lambda: 4.0,
        clock=clock,
        sleep=clock.sleep,
    )

    assert clock.now == 10.0


class _RecordingView(OsView):
    def __init__(self, events: list[str]) -> None:
        self._events = events

    def refresh_directory(self, path: Path) -> None:
        self._events.append(f"refresh {path.name}")
        super().refresh_directory(path)


def test_the_directories_are_refreshed_before_every_look(tmp_path: Path) -> None:
    events: list[str] = []
    clock = SteppedClock()
    first, second = tmp_path / "records", tmp_path / "rows"
    first.mkdir()
    second.mkdir()

    def observe() -> Observation[None]:
        events.append("observe")
        return Observation(value=None, done=events.count("observe") == 3)

    wait_until(
        observe,
        what="a record",
        progress=None,
        directories=(first, second),
        view=_RecordingView(events),
        clock=clock,
        sleep=clock.sleep,
    )

    assert events == [
        "refresh records",
        "refresh rows",
        "observe",
        "refresh records",
        "refresh rows",
        "observe",
        "refresh records",
        "refresh rows",
        "observe",
    ]


def test_a_limit_of_zero_refreshes_the_directories_before_its_one_look(
    tmp_path: Path,
) -> None:
    events: list[str] = []
    clock = SteppedClock()
    directory = tmp_path / "records"
    directory.mkdir()

    def observe() -> Observation[None]:
        events.append("observe")
        return Observation(value=None, done=False)

    with visibility_limit(0):
        wait_until(
            observe,
            what="a record",
            progress=None,
            directories=(directory,),
            view=_RecordingView(events),
            clock=clock,
            sleep=clock.sleep,
        )

    assert events == ["refresh records", "observe"]
    assert clock.sleeps == []


def _observe_record(view: SharedView, record: Path) -> Observation[bytes | None]:
    try:
        return Observation(value=view.read_bytes(record), done=True)
    except FileNotFoundError:
        return Observation(value=None, done=False)


def test_a_refresh_sees_a_file_that_a_lookup_by_path_does_not(
    tmp_path: Path,
) -> None:
    share = SimulatedShare(tmp_path, seed=3)
    writer, reader = share.host("writer"), share.host("reader")
    reader.faults.file_lag = 1
    record = tmp_path / "records" / "1.json"
    record.parent.mkdir()
    writer.write_bytes(record, b"{}")
    clock = SteppedClock()

    with visibility_limit(5):
        found = wait_until(
            lambda: _observe_record(reader, record),
            what="record 1",
            progress=None,
            directories=(record.parent,),
            view=reader,
            clock=clock,
            sleep=clock.sleep,
        )
        late = share.host("late")
        late.faults.file_lag = 1
        idle = SteppedClock()
        missed = wait_until(
            lambda: _observe_record(late, record),
            what="record 1",
            progress=None,
            directories=(),
            view=late,
            clock=idle,
            sleep=idle.sleep,
        )

    assert found == Observation(value=b"{}", done=True)
    assert clock.sleeps == []
    assert missed == Observation(value=None, done=False)


def test_the_os_view_reads_lists_and_stats_a_directory(tmp_path: Path) -> None:
    view = OsView()
    (tmp_path / "b.json").write_bytes(b"12345")
    (tmp_path / "a.json").write_bytes(b"")

    assert view.read_bytes(tmp_path / "b.json") == b"12345"
    assert view.list_directory(tmp_path) == ("a.json", "b.json")
    assert view.stat(tmp_path / "b.json") == FileStat(
        size=5,
        link_count=1,
        modified_ns=(tmp_path / "b.json").stat().st_mtime_ns,
    )
    with pytest.raises(FileNotFoundError):
        view.read_bytes(tmp_path / "absent.json")
    with pytest.raises(FileNotFoundError):
        view.stat(tmp_path / "absent.json")


def test_the_os_view_links_exclusively_and_counts_the_links(tmp_path: Path) -> None:
    view = OsView()
    staged, record = tmp_path / "staged", tmp_path / "1.json"
    staged.write_bytes(b"one")

    view.link(staged, record)

    assert view.stat(record).link_count == 2
    other = tmp_path / "other"
    other.write_bytes(b"two")
    with pytest.raises(FileExistsError):
        view.link(other, record)
    assert view.read_bytes(record) == b"one"


def test_the_os_view_renames_over_a_file_and_unlinks(tmp_path: Path) -> None:
    view = OsView()
    target = tmp_path / "index.csv"
    target.write_bytes(b"old")
    staged = tmp_path / "staged"
    staged.write_bytes(b"new")

    view.rename(staged, target)
    view.fsync_directory(tmp_path)

    assert view.read_bytes(target) == b"new"
    assert not staged.exists()
    view.unlink(target)
    assert view.list_directory(tmp_path) == ()


def test_the_os_view_refreshes_a_directory_that_is_absent(tmp_path: Path) -> None:
    view: SharedView = OsView()

    view.refresh_directory(tmp_path)
    view.refresh_directory(tmp_path / "not yet")


# --- The outcomes of things another host may still be changing ---------------------


def always(outcome: str, *, at_once: bool) -> Callable[[str], Judgement[str]]:
    """A judge that decides *outcome* at every look, of the same thing."""

    def judge(_key: str) -> Judgement[str]:
        return Judgement(outcome, at_once, "the same thing")

    return judge


def test_an_outcome_that_is_final_at_once_settles_without_a_pause(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, str(LIMIT))
    clock = SteppedClock()

    found = settled_outcomes(
        ["a"],
        always("match", at_once=True),
        at_bound="bound",
        what="a thing",
        directories=[],
        clock=clock,
        sleep=clock.sleep,
    )

    assert found == {"a": "match"}
    assert clock.sleeps == []


def test_an_outcome_that_is_not_final_settles_once_it_has_held_for_the_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, str(LIMIT))
    clock = SteppedClock()

    found = settled_outcomes(
        ["a"],
        always("stale", at_once=False),
        at_bound="bound",
        what="a thing",
        directories=[],
        clock=clock,
        sleep=clock.sleep,
    )

    assert found == {"a": "stale"}
    assert clock.now == LIMIT


def test_a_thing_that_changes_restarts_the_limit_and_ends_at_twice_the_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, str(LIMIT))
    clock = SteppedClock()
    number = iter(range(1000))

    def judge(_key: str) -> Judgement[str]:
        return Judgement("stale", False, next(number))

    found = settled_outcomes(
        ["a"],
        judge,
        at_bound="bound",
        what="a thing",
        directories=[],
        clock=clock,
        sleep=clock.sleep,
    )

    assert found == {"a": "bound"}
    assert 2 * LIMIT <= clock.now <= 3 * LIMIT


def test_each_key_settles_on_its_own_outcome(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, str(LIMIT))
    clock = SteppedClock()

    def judge(key: str) -> Judgement[str]:
        return Judgement(key.upper(), key == "a", "x")

    found = settled_outcomes(
        ["a", "b"],
        judge,
        at_bound="bound",
        what="two things",
        directories=[],
        clock=clock,
        sleep=clock.sleep,
    )

    assert found == {"a": "A", "b": "B"}

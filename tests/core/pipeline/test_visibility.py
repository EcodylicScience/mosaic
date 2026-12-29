"""The visibility limit, the wait for a file another host wrote, and the file view.

The cases cover the limit's default, its override by the environment and by a
context, its refusal of a value that is not a duration, the backoff of a wait, the
limit restarting when a newer record becomes visible, the directory refresh
before each retry, the changes of a directory that a permitted wait makes, and the
operating system view of the files.
"""

from __future__ import annotations

import errno
import tempfile
import threading
from collections.abc import Callable
from pathlib import Path

import pytest

from mosaic.core.pipeline.markers import is_atomic_temp
from mosaic.core.pipeline.visibility import (
    DIRECTORY_CHANGE_AFTER_SECONDS,
    DIRECTORY_CHANGE_SETTLES_SECONDS,
    VISIBILITY_LIMIT_VARIABLE,
    FileStat,
    Judgement,
    Observation,
    OpenRefused,
    OsView,
    SharedView,
    backoff_seconds,
    change_directories,
    directory_changes_allowed,
    is_refused_open,
    settled_outcomes,
    visibility_limit,
    visibility_limit_seconds,
    wait_until,
)
from tests.helpers import RecordingView, SimulatedShare, SteppedClock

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


@pytest.mark.parametrize(
    ("error", "refused"),
    [
        (OSError(errno.EINVAL, "Invalid argument"), True),
        (OpenRefused(errno.ENOENT, "No such file or directory"), True),
        (FileNotFoundError(errno.ENOENT, "No such file or directory"), False),
        (PermissionError(errno.EACCES, "Permission denied"), False),
        (ValueError("no layout"), False),
    ],
)
def test_a_refused_open_is_told_from_any_other_error(
    error: Exception, refused: bool
) -> None:
    assert is_refused_open(error) is refused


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


# --- The changes of a directory that a permitted wait makes ------------------------


def _changes(clock: SteppedClock) -> tuple[RecordingView, list[tuple[float, Path]]]:
    """A view of the operating system, and the time and path of each change."""
    view = RecordingView(OsView())
    changed: list[tuple[float, Path]] = []

    def note(operation: str, path: Path) -> None:
        if operation == "change_directory":
            changed.append((clock.now, path))

    view.hook = note
    return view, changed


def _wait_for_nothing(
    clock: SteppedClock,
    view: SharedView,
    *directories: Path,
    also_changed: Callable[[], list[Path]] | None = None,
    progress: Callable[[], int] | None = None,
) -> Observation[None]:
    return wait_until(
        lambda: Observation(value=None, done=False),
        what="a file that never comes",
        progress=progress,
        directories=directories,
        also_changed=also_changed,
        view=view,
        clock=clock,
        sleep=clock.sleep,
    )


def test_the_first_change_comes_after_two_minutes_and_settles_in_fifteen_seconds() -> (
    None
):
    assert DIRECTORY_CHANGE_AFTER_SECONDS == 120.0
    assert DIRECTORY_CHANGE_SETTLES_SECONDS == 15.0


@pytest.mark.parametrize(("limit", "found_at"), [(1800.0, 121.0), (100.0, 51.0)])
def test_a_permitted_wait_finds_a_hidden_file_soon_after_the_first_change(
    tmp_path: Path, limit: float, found_at: float
) -> None:
    share = SimulatedShare(tmp_path)
    reader = share.host("reader")
    reader.faults.hidden_until_changed = True
    record = tmp_path / "records" / "1.json"
    record.parent.mkdir()
    share.host("writer").write_bytes(record, b"{}")
    clock = SteppedClock()

    with visibility_limit(limit), directory_changes_allowed(tmp_path):
        found = wait_until(
            lambda: _observe_record(reader, record),
            what="record 1",
            progress=None,
            directories=(record.parent,),
            view=reader,
            clock=clock,
            sleep=clock.sleep,
        )

    assert found == Observation(value=b"{}", done=True)
    assert clock.now == found_at


def test_an_unpermitted_wait_changes_nothing_and_ends_at_the_limit(
    tmp_path: Path,
) -> None:
    share = SimulatedShare(tmp_path)
    reader = share.host("reader")
    reader.faults.hidden_until_changed = True
    record = tmp_path / "1.json"
    share.host("writer").write_bytes(record, b"{}")
    view = RecordingView(reader)
    clock = SteppedClock()

    found = wait_until(
        lambda: _observe_record(view, record),
        what="record 1",
        progress=None,
        directories=(tmp_path,),
        view=view,
        clock=clock,
        sleep=clock.sleep,
    )

    assert found == Observation(value=None, done=False)
    assert clock.now == 1800.0
    assert view.count("change_directory") == 0


def test_the_permission_ends_with_its_context(tmp_path: Path) -> None:
    clock = SteppedClock()
    view, changed = _changes(clock)

    with directory_changes_allowed(tmp_path):
        pass
    _ = _wait_for_nothing(clock, view, tmp_path)

    assert changed == []


def test_the_changes_repeat_and_the_backoff_starts_again_after_each(
    tmp_path: Path,
) -> None:
    clock = SteppedClock()
    view, changed = _changes(clock)

    with visibility_limit(300), directory_changes_allowed(tmp_path):
        _ = _wait_for_nothing(clock, view, tmp_path)

    before_the_first = [1.0, 2.0, 4.0, 8.0, 16.0, 30.0, 30.0, 29.0]
    assert [at for at, _ in changed] == [120.0, 240.0]
    assert clock.sleeps == [
        *before_the_first,
        *before_the_first,
        1.0,
        2.0,
        4.0,
        8.0,
        16.0,
        29.0,
    ]
    assert clock.now == 300.0


def test_progress_does_not_move_the_changes(tmp_path: Path) -> None:
    clock = SteppedClock()
    view, changed = _changes(clock)

    with visibility_limit(300), directory_changes_allowed(tmp_path):
        _ = _wait_for_nothing(
            clock, view, tmp_path, progress=lambda: 1 if clock.now >= 90.0 else 0
        )

    assert [at for at, _ in changed] == [120.0, 240.0, 360.0]


def test_a_limit_of_zero_makes_no_change(tmp_path: Path) -> None:
    clock = SteppedClock()
    view, changed = _changes(clock)

    with visibility_limit(0), directory_changes_allowed(tmp_path):
        _ = _wait_for_nothing(clock, view, tmp_path)

    assert changed == []


def test_a_file_seen_before_the_first_change_makes_no_change(tmp_path: Path) -> None:
    clock = SteppedClock()
    view, changed = _changes(clock)

    with directory_changes_allowed(tmp_path):
        found = wait_until(
            lambda: Observation(value=None, done=clock.now >= 100.0),
            what="a late file",
            progress=None,
            directories=(tmp_path,),
            view=view,
            clock=clock,
            sleep=clock.sleep,
        )

    assert found.done
    assert changed == []


def test_the_directories_named_at_a_change_are_changed_and_not_refreshed(
    tmp_path: Path,
) -> None:
    refreshed, named = tmp_path / "records", tmp_path / "rows"
    refreshed.mkdir()
    named.mkdir()
    clock = SteppedClock()
    view, changed = _changes(clock)
    asked: list[float] = []

    def also_changed() -> list[Path]:
        asked.append(clock.now)
        return [named, refreshed]

    with visibility_limit(150), directory_changes_allowed(tmp_path):
        _ = _wait_for_nothing(clock, view, refreshed, also_changed=also_changed)

    assert asked == [75.0]
    assert changed == [(75.0, refreshed), (75.0, named)]
    assert view.count("refresh_directory", under=named) == 0


def test_an_unpermitted_wait_does_not_ask_for_the_directories_of_a_change(
    tmp_path: Path,
) -> None:
    clock = SteppedClock()
    view, _ = _changes(clock)
    asked: list[float] = []

    def also_changed() -> list[Path]:
        asked.append(clock.now)
        return []

    _ = _wait_for_nothing(clock, view, tmp_path, also_changed=also_changed)

    assert asked == []


def test_the_settling_of_outcomes_changes_the_directories_it_is_given(
    tmp_path: Path,
) -> None:
    first, second = tmp_path / "parent", tmp_path / "output"
    first.mkdir()
    second.mkdir()
    clock = SteppedClock()
    view, changed = _changes(clock)

    with visibility_limit(LIMIT), directory_changes_allowed(tmp_path):
        _ = settled_outcomes(
            ["a"],
            always("stale", at_once=False),
            at_bound="bound",
            what="a thing",
            directories=[first],
            also_changed=lambda: [second],
            view=view,
            clock=clock,
            sleep=clock.sleep,
        )

    assert changed == [(50.0, first), (50.0, second)]


def test_a_missing_directory_is_changed_in_its_nearest_existing_parent(
    tmp_path: Path,
) -> None:
    existing = tmp_path / "runs"
    existing.mkdir()
    view = RecordingView(OsView())

    with directory_changes_allowed(tmp_path):
        changed = change_directories(
            [existing / "a" / "rows", existing / "b"], view=view
        )

    assert changed
    assert [path for _, path in view.calls if path == existing] == [existing]
    assert list(existing.iterdir()) == []


def test_the_walk_to_an_existing_parent_stops_at_the_permitted_root(
    tmp_path: Path,
) -> None:
    root = tmp_path / "dataset"
    view = RecordingView(OsView())

    with directory_changes_allowed(root):
        changed = change_directories([root / "features" / "run"], view=view)

    assert not changed
    assert [path for _, path in view.calls] == [
        root / "features" / "run",
        root / "features",
        root,
    ]
    assert list(tmp_path.iterdir()) == []


def test_a_directory_outside_the_permitted_root_is_not_changed(
    tmp_path: Path,
) -> None:
    root, linked = tmp_path / "dataset", tmp_path / "linked"
    root.mkdir()
    linked.mkdir()
    (root / "inputs").symlink_to(linked, target_is_directory=True)
    view = RecordingView(OsView())

    with directory_changes_allowed(root):
        changed = change_directories(
            [tmp_path, linked, root / "inputs", root / ".." / "linked"], view=view
        )

    assert not changed
    assert view.calls == []


def test_without_permission_no_directory_is_changed(tmp_path: Path) -> None:
    view = RecordingView(OsView())

    assert not change_directories([tmp_path], view=view)
    assert view.calls == []


def test_a_change_that_the_system_refuses_does_not_fail_the_wait(
    tmp_path: Path,
) -> None:
    locked, open_directory = tmp_path / "locked", tmp_path / "open"
    locked.mkdir()
    open_directory.mkdir()
    clock = SteppedClock()
    view = RecordingView(OsView())

    def refuse(operation: str, path: Path) -> None:
        if operation == "change_directory" and path == locked:
            raise PermissionError(path)

    view.hook = refuse

    with visibility_limit(200), directory_changes_allowed(tmp_path):
        found = _wait_for_nothing(clock, view, locked, open_directory)

    assert not found.done
    assert clock.now == 200.0
    assert view.count("change_directory", under=open_directory) == 1
    assert view.count("change_directory", under=tmp_path / "locked") == 1
    assert view.count("change_directory", under=tmp_path) == 2


def test_the_os_view_changes_a_directory_and_leaves_nothing_in_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    made: list[str] = []
    mkstemp = tempfile.mkstemp

    def noted(
        suffix: str | None = None,
        prefix: str | None = None,
        dir: str | Path | None = None,
    ) -> tuple[int, str]:
        descriptor, name = mkstemp(suffix=suffix, prefix=prefix, dir=dir)
        made.append(name)
        return descriptor, name

    monkeypatch.setattr(tempfile, "mkstemp", noted)

    OsView().change_directory(tmp_path)

    (temporary,) = [Path(name) for name in made]
    assert temporary.parent == tmp_path
    assert temporary.name.startswith(".visibility-")
    assert is_atomic_temp(temporary.name)
    assert list(tmp_path.iterdir()) == []


def test_the_os_view_creates_no_directory(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        OsView().change_directory(tmp_path / "not yet")

    assert list(tmp_path.iterdir()) == []


def test_the_permission_does_not_reach_another_thread(tmp_path: Path) -> None:
    seen: list[bool] = []

    def change() -> None:
        seen.append(change_directories([tmp_path]))

    with directory_changes_allowed(tmp_path):
        thread = threading.Thread(target=change)
        thread.start()
        thread.join()
        here = change_directories([tmp_path])

    assert (seen, here) == ([False], True)


def test_the_os_view_takes_a_temporary_file_already_removed_as_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Another host removing it must not read as a directory that is missing."""
    mkstemp = tempfile.mkstemp

    def removed_at_once(
        suffix: str | None = None,
        prefix: str | None = None,
        dir: str | Path | None = None,
    ) -> tuple[int, str]:
        descriptor, name = mkstemp(suffix=suffix, prefix=prefix, dir=dir)
        Path(name).unlink()
        return descriptor, name

    monkeypatch.setattr(tempfile, "mkstemp", removed_at_once)
    view = RecordingView(OsView())
    directory = tmp_path / "records"
    directory.mkdir()

    with directory_changes_allowed(tmp_path):
        assert change_directories([directory], view=view)

    assert view.count("change_directory") == 1

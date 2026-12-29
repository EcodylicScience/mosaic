"""A refused rename over a tracked index, and the temporary file that it leaves.

A CIFS client can remove the index and refuse the rename that replaces it. The
record of the generation is linked by then, so the temporary file holds the only
copy of the bytes the record names. The writer keeps it, and the next writer
publishes it under the lock, without a wait and without a verb.
"""

from __future__ import annotations

import errno
from collections.abc import Callable, Mapping
from pathlib import Path

import pandas as pd
import pytest

from mosaic.core.pipeline.generations import (
    NO_SIDECAR_RULES,
    GenerationBuild,
    IndexGenerationStale,
    commit_generation,
    repair_generation,
)
from mosaic.core.pipeline.visibility import (
    VISIBILITY_LIMIT_VARIABLE,
    OsView,
    visibility_limit_seconds,
)
from tests.helpers import (
    INDEX_NAME,
    WRITER,
    Appending,
    HostFaults,
    Killed,
    RecordingView,
    SimulatedShare,
    SteppedClock,
    commit_over,
    index_text,
    key_append,
    record_numbers,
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


def _keys(index: Path) -> list[str]:
    frame = pd.read_csv(index, dtype=str, keep_default_na=False)
    return frame["key"].tolist()


def _temporaries(index: Path) -> list[Path]:
    return sorted(index.parent.glob(".*.tmp"))


def _removed(path: Path) -> None:
    path.unlink(missing_ok=True)


def _emptied(path: Path) -> None:
    _ = path.write_bytes(b"")


def _seed(root: Path, index: Path, *, over_a_file: bool) -> list[str]:
    """Commit ``s`` and return the keys, over an existing file or over none.

    A history that began over an absent index holds a record of the empty file, and
    one that began over a file does not.
    """
    if over_a_file:
        index.parent.mkdir(parents=True)
        _ = index.write_bytes(index_text("x"))
    _ = commit_over(OsView(), root, index, Appending("s"), SteppedClock())
    return ["x", "s"] if over_a_file else ["s"]


def _refusing(
    index: Path, damage: Callable[[Path], None], *, times: int
) -> RecordingView:
    """A view whose first *times* renames over *index* damage it and are refused."""
    view = RecordingView(OsView())
    refused: list[Path] = []

    def hook(operation: str, path: Path) -> None:
        if operation == "rename" and path == index and len(refused) < times:
            refused.append(path)
            damage(path)
            raise PermissionError(errno.EACCES, "Permission denied", str(path))

    view.hook = hook
    return view


def _lose(root: Path, index: Path, damage: Callable[[Path], None]) -> Path:
    """Commit ``a`` and ``b`` with every rename refused, and return the kept file."""
    with pytest.raises(PermissionError, match="only copy"):
        _ = commit_over(
            _refusing(index, damage, times=1_000_000),
            root,
            index,
            Appending("a", "b"),
            SteppedClock(),
        )
    [kept] = _temporaries(index)
    return kept


def test_a_rename_refused_once_commits_every_row(tmp_path: Path, index: Path) -> None:
    keys = _seed(tmp_path, index, over_a_file=False)

    _ = commit_over(
        _refusing(index, _removed, times=1),
        tmp_path,
        index,
        Appending("a"),
        SteppedClock(),
    )

    assert _keys(index) == [*keys, "a"]
    assert _temporaries(index) == []


@pytest.mark.parametrize("damage", [_removed, _emptied], ids=["absent", "empty"])
@pytest.mark.parametrize("over_a_file", [False, True], ids=["new", "existing"])
def test_the_next_writer_restores_a_lost_index_from_the_kept_file_and_adds_its_rows(
    tmp_path: Path,
    index: Path,
    over_a_file: bool,
    damage: Callable[[Path], None],
) -> None:
    keys = _seed(tmp_path, index, over_a_file=over_a_file)
    _ = _lose(tmp_path, index, damage)
    clock = SteppedClock()

    _ = commit_over(OsView(), tmp_path, index, Appending("c"), clock)

    assert _keys(index) == [*keys, "a", "b", "c"]
    assert _temporaries(index) == []
    assert record_numbers(tmp_path, index) == [0, 1, 2, 3]
    assert clock.now < visibility_limit_seconds()


def test_the_kept_file_is_taken_by_its_content_and_not_by_its_name(
    tmp_path: Path, index: Path
) -> None:
    keys = _seed(tmp_path, index, over_a_file=True)
    kept = _lose(tmp_path, index, _removed)
    _ = kept.rename(kept.with_name(".index-repair-0123456789abcdef.tmp"))

    clock = SteppedClock()

    repaired = repair_generation(
        OsView(),
        tmp_path,
        index,
        WRITER,
        rules=NO_SIDECAR_RULES,
        clock=clock,
        sleep=clock.sleep,
    )

    assert repaired
    assert _keys(index) == [*keys, "a", "b"]
    assert _temporaries(index) == []


def test_an_absent_index_without_a_matching_file_is_still_refused(
    tmp_path: Path, index: Path
) -> None:
    _ = _seed(tmp_path, index, over_a_file=True)
    size = index.stat().st_size
    index.unlink()
    decoy = index.with_name(".index-decoy.tmp")
    _ = decoy.write_bytes(b"z" * size)

    with pytest.raises(IndexGenerationStale):
        _ = commit_over(OsView(), tmp_path, index, Appending("c"), SteppedClock())

    assert not index.exists()
    assert decoy.read_bytes() == b"z" * size


def test_a_restore_that_fails_keeps_the_file_for_a_later_writer(
    tmp_path: Path, index: Path
) -> None:
    keys = _seed(tmp_path, index, over_a_file=True)
    kept = _lose(tmp_path, index, _removed)
    view = RecordingView(OsView())

    def failing(operation: str, path: Path) -> None:
        if operation == "rename" and path == index:
            raise OSError(errno.EIO, "Input/output error", str(path))

    view.hook = failing
    with pytest.raises(OSError, match="only copy"):
        _ = commit_over(view, tmp_path, index, Appending("c"), SteppedClock())
    assert _temporaries(index) == [kept]

    _ = commit_over(OsView(), tmp_path, index, Appending("c"), SteppedClock())

    assert _keys(index) == [*keys, "a", "b", "c"]
    assert _temporaries(index) == []


def test_the_first_rows_of_a_new_index_are_restored_without_a_wait(
    tmp_path: Path, index: Path
) -> None:
    index.parent.mkdir(parents=True)
    _ = _lose(tmp_path, index, _removed)
    clock = SteppedClock()

    _ = commit_over(OsView(), tmp_path, index, Appending("c"), clock)

    assert _keys(index) == ["a", "b", "c"]
    assert record_numbers(tmp_path, index) == [0, 1, 2]
    assert clock.sleeps == []


class LostLinkReply(RecordingView):
    """A view whose first link succeeds, reports the name taken and hides the record.

    The writer then waits outside the lock for its own record to read, as after a
    hard-link reply that a network mount lost.
    """

    def __init__(self) -> None:
        super().__init__(OsView())
        self.lost = False

    def link(self, source: Path, target: Path) -> None:
        super().link(source, target)
        if not self.lost:
            self.lost = True
            self.invisible.add(target)
            raise FileExistsError(errno.EEXIST, "File exists", str(target))


def _commit_while_pending(
    root: Path,
    index: Path,
    meanwhile: Callable[[], None],
    sidecars: Mapping[str, bytes] | None = None,
) -> SteppedClock:
    """Commit ``a`` as :func:`_build_while_pending` does."""
    return _build_while_pending(
        root, index, Appending("a", sidecars=sidecars), meanwhile
    )


def _build_while_pending[V](
    root: Path,
    index: Path,
    build: Callable[[pd.DataFrame], GenerationBuild[V]],
    meanwhile: Callable[[], None],
) -> SteppedClock:
    """Commit *build* with a lost link reply, running *meanwhile* at its first wait.

    The clock of the commit is returned.
    """
    view = LostLinkReply()
    clock = SteppedClock()

    def sleep(seconds: float) -> None:
        clock.sleep(seconds)
        if view.invisible:
            meanwhile()
            view.invisible.clear()

    _ = commit_generation(
        view,
        root,
        index,
        build,
        WRITER,
        clock=clock,
        sleep=sleep,
        rules=NO_SIDECAR_RULES,
    )
    return clock


def test_a_pending_link_whose_file_another_writer_published_commits_once(
    tmp_path: Path, index: Path
) -> None:
    keys = _seed(tmp_path, index, over_a_file=True)

    def restore() -> None:
        index.unlink()
        clock = SteppedClock()
        assert repair_generation(
            OsView(),
            tmp_path,
            index,
            WRITER,
            rules=NO_SIDECAR_RULES,
            clock=clock,
            sleep=clock.sleep,
        )

    _ = _commit_while_pending(tmp_path, index, restore)

    assert _keys(index) == [*keys, "a"]
    assert record_numbers(tmp_path, index) == [0, 1, 2]
    assert _temporaries(index) == []


def test_a_pending_writer_waits_until_its_host_shows_the_published_index(
    tmp_path: Path, index: Path
) -> None:
    keys = _seed(tmp_path, index, over_a_file=True)
    view = LostLinkReply()
    clock = SteppedClock()
    published: list[float] = []

    def sleep(seconds: float) -> None:
        clock.sleep(seconds)
        if not published:
            [pending] = _temporaries(index)
            _ = pending.replace(index)
            published.append(clock())
            view.invisible = {index}
        elif len(clock.sleeps) > 4:
            view.invisible.clear()

    _ = commit_generation(
        view,
        tmp_path,
        index,
        Appending("a"),
        WRITER,
        clock=clock,
        sleep=sleep,
        rules=NO_SIDECAR_RULES,
    )

    assert len(clock.sleeps) > 4
    assert _keys(index) == [*keys, "a"]
    assert record_numbers(tmp_path, index) == [0, 1, 2]


def test_a_kept_file_that_its_writer_has_just_published_is_not_restored(
    tmp_path: Path, index: Path
) -> None:
    keys = _seed(tmp_path, index, over_a_file=True)
    kept = _lose(tmp_path, index, _removed)
    view = RecordingView(OsView())

    def publish_first(operation: str, path: Path) -> None:
        if operation == "rename" and path == index and kept.exists():
            _ = kept.replace(index)

    view.hook = publish_first

    _ = commit_over(view, tmp_path, index, Appending("c"), SteppedClock())

    assert _keys(index) == [*keys, "a", "b", "c"]
    assert record_numbers(tmp_path, index) == [0, 1, 2, 3]


def _accept(
    view: RecordingView, root: Path, index: Path, clock: SteppedClock | None = None
) -> tuple[SteppedClock, list[int]]:
    """Commit ``c`` as a commit that accepts a foreign file, and count its bases.

    The rows of each foreign file that the commit was handed are counted.
    """
    clock = clock or SteppedClock()
    accepted: list[int] = []

    def on_foreign(base: pd.DataFrame, _finishes: object) -> GenerationBuild[int]:
        accepted.append(len(base))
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
        on_foreign=on_foreign,
    )
    return clock, accepted


def test_an_accepting_commit_does_not_take_an_index_that_was_just_restored_for_empty(
    tmp_path: Path, index: Path
) -> None:
    keys = _seed(tmp_path, index, over_a_file=True)
    kept = _lose(tmp_path, index, _removed)
    view = RecordingView(OsView())

    def publish_first(operation: str, path: Path) -> None:
        if operation == "rename" and path == index and kept.exists():
            _ = kept.replace(index)

    view.hook = publish_first

    _, accepted = _accept(view, tmp_path, index)

    assert accepted == []
    assert _keys(index) == [*keys, "a", "b", "c"]


def test_an_accepting_commit_waits_when_a_listed_kept_file_is_gone(
    tmp_path: Path, index: Path
) -> None:
    keys = _seed(tmp_path, index, over_a_file=True)
    kept = _lose(tmp_path, index, _removed)
    view = RecordingView(OsView())

    def publish_after_the_listing(operation: str, path: Path) -> None:
        if operation == "stat" and path == kept and kept.exists():
            _ = kept.replace(index)

    view.hook = publish_after_the_listing

    _, accepted = _accept(view, tmp_path, index)

    assert accepted == []
    assert _keys(index) == [*keys, "a", "b", "c"]


def _lose_first_rows(root: Path, index: Path) -> Path:
    """Lose the first generation of a new index, which its rows file can replay."""
    index.parent.mkdir(parents=True)
    file = write_rows_file(root, "1", [key_append(INDEX_NAME, "a")])
    build = rows_build(root, file, 1, 1, INDEX_NAME)
    with pytest.raises(PermissionError, match="only copy"):
        _ = commit_over(
            _refusing(index, _removed, times=1_000_000),
            root,
            index,
            build,
            SteppedClock(),
        )
    [kept] = _temporaries(index)
    return kept


class ListsAGoneFile(RecordingView):
    """A view that goes on listing one file that is gone, *times* times or always."""

    def __init__(self, gone: Path, times: float = float("inf")) -> None:
        super().__init__(OsView())
        self.gone = gone
        self.times = times

    def list_directory(self, path: Path) -> tuple[str, ...]:
        names = super().list_directory(path)
        if path != self.gone.parent or self.times <= 0:
            return names
        self.times -= 1
        return (*names, self.gone.name)


def test_a_file_that_stays_listed_after_it_is_gone_does_not_stop_a_repair(
    tmp_path: Path, index: Path
) -> None:
    kept = _lose_first_rows(tmp_path, index)
    kept.unlink()
    clock = SteppedClock()

    _ = commit_over(
        ListsAGoneFile(kept),
        tmp_path,
        index,
        Appending("c"),
        clock,
        wall_clock=wall_clock_of(clock),
    )

    assert _keys(index) == ["a", "c"]


def test_a_host_that_lists_a_gone_file_is_looked_at_twice_before_the_refusal(
    tmp_path: Path, index: Path
) -> None:
    _ = _seed(tmp_path, index, over_a_file=True)
    index.unlink()
    view = ListsAGoneFile(index.with_name(".index-gone.tmp"))
    clock = SteppedClock()

    with pytest.raises(IndexGenerationStale):
        _ = commit_over(view, tmp_path, index, Appending("c"), clock)

    looks = len(clock.sleeps) + 1
    assert view.calls.count(("list_directory", index.parent)) == 2 * looks
    assert not index.exists()


def test_the_last_look_takes_an_index_that_another_host_has_just_repaired(
    tmp_path: Path, index: Path
) -> None:
    _lose_first_rows(tmp_path, index).unlink()
    share = SimulatedShare(tmp_path)
    lagging = share.host("lagging")
    lagging.faults = HostFaults(file_lag=10, listing_lag=10)
    view = RecordingView(lagging)
    clock = SteppedClock()
    repaired: list[float] = []

    def repair_at_the_last_look(operation: str, path: Path) -> None:
        due = clock.now >= visibility_limit_seconds()
        if repaired or not due or operation != "read_bytes" or path != index:
            return
        repaired.append(clock.now)
        repairing = SteppedClock()
        assert repair_generation(
            share.host("repairing"),
            tmp_path,
            index,
            WRITER,
            rules=NO_SIDECAR_RULES,
            clock=repairing,
            sleep=repairing.sleep,
            wall_clock=wall_clock_of(repairing),
        )

    view.hook = repair_at_the_last_look

    _ = commit_over(
        view,
        tmp_path,
        index,
        Appending("c"),
        clock,
        wall_clock=wall_clock_of(clock),
    )

    assert repaired == [visibility_limit_seconds()]
    assert _keys(index) == ["a", "c"]


def test_an_accepting_commit_takes_an_index_published_during_its_last_look(
    tmp_path: Path, index: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, "0")
    keys = _seed(tmp_path, index, over_a_file=True)
    published = index.read_bytes()
    index.unlink()
    view = RecordingView(OsView())

    def publish_at_the_listing(operation: str, path: Path) -> None:
        if operation == "list_directory" and path == index.parent:
            _ = index.write_bytes(published)

    view.hook = publish_at_the_listing

    _, accepted = _accept(view, tmp_path, index)

    assert accepted == []
    assert _keys(index) == [*keys, "c"]


def test_an_accepting_commit_does_not_take_an_empty_index_on_its_second_look(
    tmp_path: Path, index: Path
) -> None:
    keys = _seed(tmp_path, index, over_a_file=True)
    view = ListsAGoneFile(index.with_name(".index-gone.tmp"), times=1)
    clock = SteppedClock()

    def miss_until_the_clock_moves(operation: str, path: Path) -> None:
        if operation == "read_bytes" and path == index and clock.now == 0:
            raise FileNotFoundError(errno.ENOENT, "No such file", str(path))

    view.hook = miss_until_the_clock_moves

    _, accepted = _accept(view, tmp_path, index, clock)

    assert accepted == []
    assert _keys(index) == [*keys, "c"]


def test_the_second_look_refreshes_a_host_that_lags_behind_a_publication(
    tmp_path: Path, index: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(VISIBILITY_LIMIT_VARIABLE, "0")
    keys = _seed(tmp_path, index, over_a_file=True)
    kept = _lose(tmp_path, index, _removed)
    recorded = kept.read_bytes()
    share = SimulatedShare(tmp_path)
    other = share.host("other")
    lagging = share.host("lagging")
    lagging.faults = HostFaults(file_lag=10, listing_lag=10)
    view = RecordingView(lagging)
    steps: list[str] = []

    def remove_then_publish(operation: str, path: Path) -> None:
        if not steps and operation == "read_bytes" and path == index:
            steps.append("removed")
            other.unlink(kept)
        elif steps == ["removed"] and operation == "stat" and path == kept:
            steps.append("published")
            other.write_bytes(index, recorded)
            _ = commit_over(other, tmp_path, index, Appending("n"), SteppedClock())

    view.hook = remove_then_publish

    _ = commit_over(view, tmp_path, index, Appending("c"), SteppedClock())

    assert steps == ["removed", "published"]
    assert _keys(index) == [*keys, "a", "b", "n", "c"]


def test_a_repair_that_is_due_does_not_replay_over_a_generation_just_published(
    tmp_path: Path, index: Path
) -> None:
    kept = _lose_first_rows(tmp_path, index)
    view = RecordingView(OsView())
    view.invisible = {kept}
    clock = SteppedClock()
    published: list[float] = []

    def publish_when_due(operation: str, path: Path) -> None:
        if operation == "list_directory" and clock.now >= visibility_limit_seconds():
            view.invisible.clear()
        if operation == "stat" and path == kept and kept.exists():
            published.append(clock.now)
            _ = kept.replace(index)
            _ = commit_over(OsView(), tmp_path, index, Appending("n"), SteppedClock())

    view.hook = publish_when_due

    _ = commit_over(
        view,
        tmp_path,
        index,
        Appending("c"),
        clock,
        wall_clock=wall_clock_of(clock),
    )

    assert len(published) == 1
    assert published[0] >= visibility_limit_seconds()
    assert _keys(index) == ["a", "n", "c"]


def test_a_kept_file_is_not_restored_over_a_generation_that_a_fresh_look_shows(
    tmp_path: Path, index: Path
) -> None:
    keys = _seed(tmp_path, index, over_a_file=True)
    kept = _lose(tmp_path, index, _removed)
    view = RecordingView(OsView())
    added: list[int] = []

    def replay_and_add(operation: str, path: Path) -> None:
        read = ("read_bytes", kept) in view.calls
        if operation == "refresh_directory" and read and not added:
            added.append(1)
            _ = index.write_bytes(kept.read_bytes())
            _ = commit_over(OsView(), tmp_path, index, Appending("n"), SteppedClock())

    view.hook = replay_and_add

    _ = commit_over(view, tmp_path, index, Appending("c"), SteppedClock())

    assert added == [1]
    assert _keys(index) == [*keys, "a", "b", "n", "c"]


def test_a_pending_writer_commits_under_a_later_generation_whose_sidecar_was_edited(
    tmp_path: Path, index: Path
) -> None:
    keys = _seed(tmp_path, index, over_a_file=True)
    name = "features/speed/params.json"

    def add_and_edit() -> None:
        [pending] = _temporaries(index)
        _ = pending.replace(index)
        newer = Appending("c", sidecars={name: b"new"})
        _ = commit_over(OsView(), tmp_path, index, newer, SteppedClock())
        _ = (tmp_path / name).write_bytes(b"edited")

    clock = _commit_while_pending(tmp_path, index, add_and_edit)

    assert len(clock.sleeps) == 1
    assert _keys(index) == [*keys, "a", "c"]
    assert (tmp_path / name).read_bytes() == b"edited"


def test_an_accepting_commit_looks_again_before_it_takes_an_empty_index(
    tmp_path: Path, index: Path
) -> None:
    keys = _seed(tmp_path, index, over_a_file=True)
    view = RecordingView(OsView())
    view.invisible = {index}

    def shown_after_a_refresh(operation: str, path: Path) -> None:
        if operation == "refresh_directory" and path == index.parent and view.misses:
            view.invisible.clear()

    view.hook = shown_after_a_refresh

    _, accepted = _accept(view, tmp_path, index)

    assert accepted == []
    assert _keys(index) == [*keys, "c"]


def test_an_accepting_commit_takes_an_index_that_stays_empty(
    tmp_path: Path, index: Path
) -> None:
    _ = _seed(tmp_path, index, over_a_file=True)
    index.unlink()

    _, accepted = _accept(RecordingView(OsView()), tmp_path, index)

    assert accepted == [0]
    assert _keys(index) == ["c"]


def test_a_pending_writer_does_not_put_its_file_over_a_later_generation(
    tmp_path: Path, index: Path
) -> None:
    keys = _seed(tmp_path, index, over_a_file=True)

    def replay_and_add() -> None:
        [pending] = _temporaries(index)
        _ = index.write_bytes(pending.read_bytes())
        _ = commit_over(OsView(), tmp_path, index, Appending("c"), SteppedClock())

    _ = _commit_while_pending(tmp_path, index, replay_and_add)

    assert _keys(index) == [*keys, "a", "c"]
    assert record_numbers(tmp_path, index) == [0, 1, 2, 3]
    assert _temporaries(index) == []


def test_a_pending_writer_commits_under_a_later_generation_that_was_not_published(
    tmp_path: Path, index: Path
) -> None:
    keys = _seed(tmp_path, index, over_a_file=True)

    def add_and_die() -> None:
        [pending] = _temporaries(index)
        _ = pending.replace(index)
        _ = commit_over(OsView(), tmp_path, index, Appending("c"), SteppedClock())
        dying = RecordingView(OsView())

        def die(operation: str, path: Path) -> None:
            if operation == "rename" and path == index:
                raise Killed

        dying.hook = die
        with pytest.raises(Killed):
            _ = commit_over(dying, tmp_path, index, Appending("d"), SteppedClock())

    clock = _commit_while_pending(tmp_path, index, add_and_die)

    assert len(clock.sleeps) == 1
    assert _keys(index) == [*keys, "a", "c"]
    assert record_numbers(tmp_path, index) == [0, 1, 2, 3, 4]


def test_a_pending_link_that_was_published_commits_beside_a_refused_sidecar(
    tmp_path: Path, index: Path
) -> None:
    keys = _seed(tmp_path, index, over_a_file=True)
    sidecar = tmp_path / "features/speed/run-a/params.json"
    sidecar.parent.mkdir(parents=True)
    body = b'{"a": 1}'
    view = LostLinkReply()
    clock = SteppedClock()

    def refuse_the_sidecar(operation: str, path: Path) -> None:
        if operation == "read_bytes" and path == sidecar:
            raise OSError(errno.EINVAL, "Invalid argument", str(path))

    view.hook = refuse_the_sidecar

    def sleep(seconds: float) -> None:
        clock.sleep(seconds)
        if view.invisible:
            [pending] = _temporaries(index)
            _ = pending.replace(index)
            _ = sidecar.write_bytes(body)
            view.invisible.clear()

    _ = commit_generation(
        view,
        tmp_path,
        index,
        Appending("a", sidecars={sidecar.relative_to(tmp_path).as_posix(): body}),
        WRITER,
        clock=clock,
        sleep=sleep,
        rules=NO_SIDECAR_RULES,
    )

    assert len(clock.sleeps) == 1
    assert _keys(index) == [*keys, "a"]
    assert record_numbers(tmp_path, index) == [0, 1, 2]


def test_a_pending_writer_replays_its_generation_when_its_file_is_lost(
    tmp_path: Path, index: Path
) -> None:
    file = write_rows_file(
        tmp_path, "1", [key_append(INDEX_NAME, "s"), key_append(INDEX_NAME, "a")]
    )
    first = rows_build(tmp_path, file, 1, 1, INDEX_NAME)
    _ = commit_over(OsView(), tmp_path, index, first, SteppedClock())

    def lose_the_file() -> None:
        [pending] = _temporaries(index)
        pending.unlink()

    second = rows_build(tmp_path, file, 2, 2, INDEX_NAME)
    _ = _build_while_pending(tmp_path, index, second, lose_the_file)

    assert _keys(index) == ["s", "a"]
    assert record_numbers(tmp_path, index) == [0, 1, 2]


def test_a_pending_link_commits_once_under_a_later_generation(
    tmp_path: Path, index: Path
) -> None:
    keys = _seed(tmp_path, index, over_a_file=True)

    def restore_and_add() -> None:
        index.unlink()
        _ = commit_over(OsView(), tmp_path, index, Appending("c"), SteppedClock())

    _ = _commit_while_pending(tmp_path, index, restore_and_add)

    assert _keys(index) == [*keys, "a", "c"]
    assert record_numbers(tmp_path, index) == [0, 1, 2, 3]
    assert _temporaries(index) == []


def test_a_pending_link_whose_file_is_gone_over_other_content_still_raises(
    tmp_path: Path, index: Path
) -> None:
    _ = _seed(tmp_path, index, over_a_file=True)

    def replace_with_other_content() -> None:
        [pending] = _temporaries(index)
        pending.unlink()
        _ = index.write_bytes(index_text("z"))

    with pytest.raises(IndexGenerationStale):
        _ = _commit_while_pending(tmp_path, index, replace_with_other_content)

    assert _keys(index) == ["z"]


def test_a_pending_writer_leaves_a_sidecar_that_a_later_generation_wrote(
    tmp_path: Path, index: Path
) -> None:
    keys = _seed(tmp_path, index, over_a_file=True)
    name = "features/speed/params.json"
    sidecar = tmp_path / name
    _ = sidecar.write_bytes(b"old")

    def restore_change_and_add() -> None:
        index.unlink()
        newer = Appending("c", sidecars={name: b"new"})
        _ = commit_over(OsView(), tmp_path, index, newer, SteppedClock())
        _ = commit_over(OsView(), tmp_path, index, Appending("d"), SteppedClock())

    _ = _commit_while_pending(
        tmp_path, index, restore_change_and_add, sidecars={name: b"old"}
    )

    assert sidecar.read_bytes() == b"new"
    assert _keys(index) == [*keys, "a", "c", "d"]


def test_a_pending_writer_writes_a_sidecar_that_no_later_generation_names(
    tmp_path: Path, index: Path
) -> None:
    keys = _seed(tmp_path, index, over_a_file=True)
    name = "features/speed/run/params.json"
    sidecar = tmp_path / name

    def restore_add_and_show_the_folder() -> None:
        index.unlink()
        _ = commit_over(OsView(), tmp_path, index, Appending("c"), SteppedClock())
        sidecar.parent.mkdir()

    _ = _commit_while_pending(
        tmp_path, index, restore_add_and_show_the_folder, sidecars={name: b"old"}
    )

    assert sidecar.read_bytes() == b"old"
    assert _keys(index) == [*keys, "a", "c"]

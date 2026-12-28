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
    RecordingView,
    SteppedClock,
    commit_over,
    index_text,
    record_numbers,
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
) -> None:
    """Commit ``a`` with a lost link reply, running *meanwhile* at its first wait."""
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
        Appending("a", sidecars=sidecars),
        WRITER,
        clock=clock,
        sleep=sleep,
        rules=NO_SIDECAR_RULES,
    )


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

    _commit_while_pending(tmp_path, index, restore)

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


def test_a_pending_link_commits_once_under_a_later_generation(
    tmp_path: Path, index: Path
) -> None:
    keys = _seed(tmp_path, index, over_a_file=True)

    def restore_and_add() -> None:
        index.unlink()
        _ = commit_over(OsView(), tmp_path, index, Appending("c"), SteppedClock())

    _commit_while_pending(tmp_path, index, restore_and_add)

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
        _commit_while_pending(tmp_path, index, replace_with_other_content)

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

    _commit_while_pending(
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

    _commit_while_pending(
        tmp_path, index, restore_add_and_show_the_folder, sidecars={name: b"old"}
    )

    assert sidecar.read_bytes() == b"old"
    assert _keys(index) == [*keys, "a", "c"]

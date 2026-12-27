"""A refused rename over a file loses neither the file nor its new content.

A Linux CIFS client whose server refuses a rename unlinks the target and renames
again, and can return ``EACCES`` with the target gone. These cases fake such a
rename and check which of the two files is left.
"""

from __future__ import annotations

import errno
import os
import time
from collections.abc import Callable
from pathlib import Path

import pytest

from mosaic.core.pipeline._utils import atomic_write
from mosaic.core.pipeline.publish_temp import REPLACE_RETRY_SECONDS, move_into_place
from tests.helpers import SteppedClock

OLD = "old content"
NEW = "new content"


@pytest.fixture
def final(tmp_path: Path) -> Path:
    path = tmp_path / "index.csv"
    _ = path.write_text(OLD)
    return path


@pytest.fixture
def temporary(tmp_path: Path) -> Path:
    path = tmp_path / ".index-token.tmp"
    _ = path.write_text(NEW)
    return path


class FakeRename:
    """A rename that refuses its first calls, after doing *damage* to the target."""

    def __init__(
        self,
        refusals: int,
        damage: Callable[[Path], object] | None = None,
        code: int = errno.EACCES,
    ) -> None:
        self.refusals = refusals
        self.damage = damage
        self.code = code
        self.calls = 0

    def __call__(self, source: Path, target: Path) -> None:
        self.calls += 1
        if self.calls <= self.refusals:
            if self.damage is not None:
                _ = self.damage(target)
            raise OSError(self.code, os.strerror(self.code), str(source))
        os.replace(source, target)


ALWAYS = 1_000_000


def _removed(target: Path) -> None:
    target.unlink(missing_ok=True)


def _emptied(target: Path) -> None:
    _ = target.write_bytes(b"")


def _move(
    temporary: Path, final: Path, rename: FakeRename, clock: SteppedClock
) -> None:
    move_into_place(temporary, final, rename=rename, clock=clock, sleep=clock.sleep)


def test_a_rename_that_removed_the_target_and_refused_is_retried(
    temporary: Path, final: Path
) -> None:
    clock = SteppedClock()
    rename = FakeRename(1, _removed)

    _move(temporary, final, rename, clock)

    assert final.read_text() == NEW
    assert not temporary.exists()
    assert rename.calls == 2
    assert len(clock.sleeps) == 1


@pytest.mark.parametrize("damage", [_removed, _emptied], ids=["absent", "empty"])
def test_a_refusal_past_the_limit_with_the_target_lost_keeps_the_temporary_file(
    temporary: Path, final: Path, damage: Callable[[Path], None]
) -> None:
    clock = SteppedClock()

    with pytest.raises(PermissionError) as raised:
        _move(temporary, final, FakeRename(ALWAYS, damage), clock)

    assert temporary.read_text() == NEW
    assert raised.value.errno == errno.EACCES
    assert str(temporary) in str(raised.value)
    assert "only copy" in str(raised.value)
    assert REPLACE_RETRY_SECONDS <= clock.now < REPLACE_RETRY_SECONDS + 2.0


def test_a_refusal_past_the_limit_with_the_target_intact_removes_the_temporary_file(
    temporary: Path, final: Path
) -> None:
    with pytest.raises(PermissionError):
        _move(temporary, final, FakeRename(ALWAYS), SteppedClock())

    assert final.read_text() == OLD
    assert not temporary.exists()


def test_a_busy_target_is_retried(temporary: Path, final: Path) -> None:
    rename = FakeRename(2, code=errno.EBUSY)

    _move(temporary, final, rename, SteppedClock())

    assert final.read_text() == NEW
    assert rename.calls == 3


def test_another_error_is_raised_without_a_retry(temporary: Path, final: Path) -> None:
    clock = SteppedClock()
    rename = FakeRename(ALWAYS, code=errno.EIO)

    with pytest.raises(OSError) as raised:
        _move(temporary, final, rename, clock)

    assert raised.value.errno == errno.EIO
    assert rename.calls == 1
    assert clock.sleeps == []
    assert not temporary.exists()
    assert final.read_text() == OLD


def test_an_interrupt_during_a_pause_with_the_target_gone_keeps_the_temporary_file(
    temporary: Path, final: Path
) -> None:
    def interrupted(seconds: float) -> None:
        del seconds
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt) as raised:
        move_into_place(
            temporary,
            final,
            rename=FakeRename(ALWAYS, _removed),
            clock=SteppedClock(),
            sleep=interrupted,
        )

    assert temporary.read_text() == NEW
    assert str(temporary) in "".join(raised.value.__notes__)


def test_atomic_write_keeps_the_new_content_over_a_rename_that_removed_the_target(
    final: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    replace = os.replace
    calls: list[str] = []
    sleeps: list[float] = []

    def refusing(source: str | Path, destination: str | Path) -> None:
        calls.append(str(destination))
        if len(calls) == 1:
            Path(destination).unlink()
            raise PermissionError(errno.EACCES, "Permission denied", str(source))
        replace(source, destination)

    monkeypatch.setattr(os, "replace", refusing)
    monkeypatch.setattr(time, "sleep", sleeps.append)

    atomic_write(final, lambda temp: temp.write_text(NEW))

    assert final.read_text() == NEW
    assert [path.name for path in final.parent.iterdir()] == [final.name]
    assert len(sleeps) == 1


def test_a_lost_target_keeps_the_temporary_file_after_any_failure(
    temporary: Path, final: Path
) -> None:
    final.unlink()

    with pytest.raises(OSError, match="only copy"):
        move_into_place(
            temporary,
            final,
            rename=FakeRename(ALWAYS, code=errno.EIO),
            target_lost=True,
        )

    assert temporary.read_text() == NEW

"""Completion and in-flight markers, in isolation.

No ``Dataset``, no TREx: these exercise
:mod:`mosaic.core.pipeline.markers` alone, so a failure here localizes to the
marker contract rather than to whatever stage is using it.

The run-log side is built by writing real JSONL through
:class:`~mosaic.runlog.JsonlRunLog`, not by stubbing the reader, because the
liveness rule depends on how ``reduce_run_log`` folds events into a status.
"""

from __future__ import annotations

import datetime
import errno
import json
import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest

import mosaic.core.pipeline.markers as markers
from mosaic.core.pipeline.markers import (
    INFLIGHT_GRACE_SECONDS,
    INFLIGHT_MARKER_NAME,
    INFLIGHT_MIN_TTL_SECONDS,
    MARKER_SCHEMA_VERSION,
    InflightMarker,
    PhaseMarker,
    claim_unread,
    clear_inflight,
    clear_phase_marker,
    clear_phase_markers,
    current_boot_id,
    inflight_expiry,
    inflight_marker_path,
    names_this_process,
    new_inflight,
    phase_marker_path,
    process_running,
    process_running_since,
    read_inflight,
    read_phase_marker,
    refresh_inflight,
    same_process,
    take_over,
    try_create_inflight,
    write_inflight,
    write_phase_marker,
)
from mosaic.core.pipeline.process_liveness import inflight_state
from mosaic.runlog import JsonlRunLog, pid_namespaces_agree, run_log_path
from tests.helpers import (
    UNREAD_CLAIM,
    CHILD_TIMEOUT_SECONDS,
    failing_claim_reads,
    in_pid_namespace,
    taker_of,
    unwaited_claim_reads,
    wait_for,
)

UTC = datetime.timezone.utc


def instant(offset_seconds: float) -> datetime.datetime:
    """A fixed reference instant, shifted by *offset_seconds*."""
    return datetime.datetime(2026, 7, 27, 12, 0, tzinfo=UTC) + datetime.timedelta(
        seconds=offset_seconds
    )


def write_run_log(base_dir: Path, execution_id: str, *, terminal: str | None) -> None:
    """Emit a real run-log for *execution_id*, optionally ending it."""
    log = JsonlRunLog(run_log_path(base_dir, execution_id), execution_id)
    log.started(kind="trex", target="trex-track")
    if terminal == "finished":
        log.finished()
    elif terminal == "failed":
        log.failed("boom")
    elif terminal == "cancelled":
        log.cancelled()
    log.close()


# --- Phase markers --------------------------------------------------------


def test_phase_marker_round_trips(tmp_path: Path) -> None:
    marker = PhaseMarker(
        phase="convert",
        run_id="trex-abc",
        params_hash="hash-convert",
        execution_id="EXEC1",
        completed_at="2026-07-27T12:00:00+00:00",
        source="media_raw/seq/vid1.mp4",
        recorded_output="_tracking/trex/trex-abc/seq/vid1.pv",
    )
    write_phase_marker(tmp_path, marker)

    assert read_phase_marker(tmp_path, "convert") == marker
    assert read_phase_marker(tmp_path, "track") is None


def test_a_rebuild_marker_round_trips_and_clears(tmp_path: Path) -> None:
    marker = PhaseMarker(
        phase="rebuild",
        run_id="rebuild-lmt-events.0.1-abcd1234",
        execution_id="EXEC1",
        completed_at="2026-11-26T12:00:00+00:00",
        source="media_raw/seq/recording.sqlite",
        source_uid="d41d8cd98f00b204e9800998ecf8427e",
    )
    write_phase_marker(tmp_path, marker)

    assert read_phase_marker(tmp_path, "rebuild") == marker

    clear_phase_markers(tmp_path)
    assert read_phase_marker(tmp_path, "rebuild") is None


def test_absent_marker_reads_as_none(tmp_path: Path) -> None:
    assert read_phase_marker(tmp_path, "convert") is None


def test_torn_marker_reads_as_none(tmp_path: Path) -> None:
    """A half-written file must not be mistaken for a completion record."""
    path = phase_marker_path(tmp_path, "convert")
    _ = path.write_text('{"phase": "conv')

    assert read_phase_marker(tmp_path, "convert") is None


def test_a_marker_that_is_not_text_reads_as_none(tmp_path: Path) -> None:
    """``read_text`` raises UnicodeDecodeError, which is a ValueError, not an OSError.

    A marker exists to make a run resumable; one that crashes the run instead
    is worse than one that is ignored.
    """
    _ = phase_marker_path(tmp_path, "convert").write_bytes(b"\xff\xfe\x00binary")
    _ = inflight_marker_path(tmp_path).write_bytes(b"\xff\xfe\x00binary")

    assert read_phase_marker(tmp_path, "convert") is None
    assert read_inflight(tmp_path) == UNREAD_CLAIM


def test_newer_schema_marker_reads_as_none(tmp_path: Path) -> None:
    """Reuse needs a completion contract this version understands."""
    path = phase_marker_path(tmp_path, "track")
    _ = path.write_text(
        json.dumps({"schema_version": MARKER_SCHEMA_VERSION + 1, "phase": "track"})
    )

    assert read_phase_marker(tmp_path, "track") is None


def test_unknown_fields_are_ignored(tmp_path: Path) -> None:
    """Forward compatibility within a schema version: extra keys are additive."""
    path = phase_marker_path(tmp_path, "track")
    _ = path.write_text(
        json.dumps(
            {
                "schema_version": MARKER_SCHEMA_VERSION,
                "phase": "track",
                "source": "a/b.mp4",
                "something_a_later_version_added": 7,
            }
        )
    )

    marker = read_phase_marker(tmp_path, "track")
    assert marker is not None
    assert marker.source == "a/b.mp4"


def test_marker_naming_the_other_phase_reads_as_none(tmp_path: Path) -> None:
    """A file whose body disagrees with its name is not a trustworthy record."""
    path = phase_marker_path(tmp_path, "track")
    _ = path.write_text(
        json.dumps({"schema_version": MARKER_SCHEMA_VERSION, "phase": "convert"})
    )

    assert read_phase_marker(tmp_path, "track") is None


def test_writes_leave_no_temp_sibling(tmp_path: Path) -> None:
    """An orphan temp beside a marker would be swept as an unknown file."""
    write_phase_marker(tmp_path, PhaseMarker(phase="convert"))
    write_inflight(tmp_path, InflightMarker(execution_id="EXEC1"))

    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(
        [".mosaic-convert.json", INFLIGHT_MARKER_NAME]
    )


def test_clearing_markers(tmp_path: Path) -> None:
    write_phase_marker(tmp_path, PhaseMarker(phase="convert"))
    write_phase_marker(tmp_path, PhaseMarker(phase="track"))

    clear_phase_marker(tmp_path, "track")
    assert read_phase_marker(tmp_path, "convert") is not None
    assert read_phase_marker(tmp_path, "track") is None

    clear_phase_markers(tmp_path)
    assert read_phase_marker(tmp_path, "convert") is None

    clear_phase_markers(tmp_path)  # idempotent


# --- In-flight claims -----------------------------------------------------


def test_inflight_round_trips_and_clears(tmp_path: Path) -> None:
    marker = new_inflight(
        execution_id="EXEC1", host="box", pid=42, phase="track", idle_seconds=900
    )
    write_inflight(tmp_path, marker)

    assert read_inflight(tmp_path) == marker

    clear_inflight(tmp_path)
    assert read_inflight(tmp_path) is None
    assert not inflight_marker_path(tmp_path).exists()

    clear_inflight(tmp_path)  # idempotent


def test_only_the_stand_in_of_a_claim_that_cannot_be_read_is_unread() -> None:
    assert claim_unread(UNREAD_CLAIM)
    assert not claim_unread(None)
    assert not claim_unread(InflightMarker())
    assert not claim_unread(
        new_inflight(
            execution_id="EXEC1", host="box", pid=42, phase=None, idle_seconds=900
        )
    )


def test_an_absent_claim_reads_none_without_a_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    slept: list[float] = []
    monkeypatch.setattr("mosaic.core.pipeline.markers.time.sleep", slept.append)

    assert read_inflight(tmp_path) is None
    assert read_inflight(tmp_path / "no-such-directory") is None
    assert slept == []


def test_a_claim_read_that_fails_once_is_read_on_the_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    marker = new_inflight(
        execution_id="EXEC1", host="box", pid=42, phase="track", idle_seconds=900
    )
    write_inflight(tmp_path, marker)
    failed = failing_claim_reads(monkeypatch, times=1)

    assert read_inflight(tmp_path) == marker
    assert len(failed) == 1


def test_a_claim_that_stays_unreadable_reads_unread_and_stays_on_disk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_inflight(
        tmp_path,
        new_inflight(
            execution_id="EXEC1", host="box", pid=42, phase=None, idle_seconds=900
        ),
    )
    failed = failing_claim_reads(monkeypatch)

    assert read_inflight(tmp_path) == UNREAD_CLAIM
    assert len(failed) > 1
    assert inflight_marker_path(tmp_path).exists()


def test_a_claim_that_does_not_parse_reads_unread_after_a_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    unwaited_claim_reads(monkeypatch)
    _ = inflight_marker_path(tmp_path).write_text('{"execution_id": "EXE')

    assert read_inflight(tmp_path) == UNREAD_CLAIM
    assert inflight_marker_path(tmp_path).exists()


def test_a_claim_that_does_not_parse_the_first_time_is_read_on_the_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    marker = new_inflight(
        execution_id="EXEC1", host="box", pid=42, phase=None, idle_seconds=900
    )
    path = inflight_marker_path(tmp_path)
    _ = path.write_text('{"execution_id": "EXE')

    def finish_the_write(_seconds: float) -> None:
        _ = path.write_text(marker.model_dump_json())

    monkeypatch.setattr("mosaic.core.pipeline.markers.time.sleep", finish_the_write)

    assert read_inflight(tmp_path) == marker


def test_an_unread_claim_is_neither_released_nor_refreshed_by_a_holder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mine = new_inflight(
        execution_id="EXEC1", host="box", pid=42, phase=None, idle_seconds=900
    )
    write_inflight(tmp_path, mine)
    _ = failing_claim_reads(monkeypatch)

    assert refresh_inflight(tmp_path, mine, 60.0) == mine
    clear_inflight(tmp_path, execution_id="EXEC1")

    monkeypatch.undo()
    assert read_inflight(tmp_path) == mine


def test_newer_schema_inflight_is_still_honoured(tmp_path: Path) -> None:
    """Unlike a phase marker: refusing to read a claim would steal a live directory."""
    _ = inflight_marker_path(tmp_path).write_text(
        json.dumps(
            {
                "schema_version": MARKER_SCHEMA_VERSION + 1,
                "execution_id": "OTHER",
                "expires_at": instant(3600).isoformat(),
            }
        )
    )

    marker = read_inflight(tmp_path)
    assert marker is not None
    assert marker.execution_id == "OTHER"


def test_expiry_adds_the_grace_to_the_idle_bound() -> None:
    """A refreshed claim need only outlast one idle window, so idle+grace covers it."""
    long_idle = 6 * 3600
    stamp = inflight_expiry(long_idle, instant(0))

    assert datetime.datetime.fromisoformat(stamp) == instant(
        long_idle + INFLIGHT_GRACE_SECONDS
    )


def test_expiry_has_a_floor() -> None:
    """A short idle bound must not produce a claim that expires during setup."""
    stamp = inflight_expiry(1, instant(0))

    assert datetime.datetime.fromisoformat(stamp) == instant(INFLIGHT_MIN_TTL_SECONDS)


def test_refresh_extends_the_expiry_and_keeps_identity(tmp_path: Path) -> None:
    """The activity signal re-stamps a live claim's expiry, moving nothing else."""
    marker = new_inflight(
        execution_id="EXEC1", host="box", pid=7, phase="track", idle_seconds=900
    )
    write_inflight(tmp_path, marker)

    refreshed = refresh_inflight(tmp_path, marker, 900, now=instant(1000))

    assert refreshed.expires_at == inflight_expiry(900, instant(1000))
    assert refreshed.expires_at != marker.expires_at, "the expiry must move forward"
    # Only the expiry changes; every identity field is preserved.
    assert refreshed.model_dump(exclude={"expires_at"}) == marker.model_dump(
        exclude={"expires_at"}
    )
    assert read_inflight(tmp_path) == refreshed, "the refresh is persisted to disk"


# --- Claim ownership ------------------------------------------------------
#
# A claim must be taken exclusively, and released only by its holder.
#
# ``open_entry`` said it "takes" the entry and took nothing: it mkdir'd, *read* the
# in-flight marker, and returned. The caller's ``claim()`` landed hundreds of lines
# later inside per-phase code, so two executions could both read the directory as free
# and both proceed -- and the write was ``os.replace``, last-writer-wins, with no
# ``O_EXCL`` anywhere in the toolkit.
#
# Worse, the loser did not need to win the race to do damage. On the reuse-hit path no
# claim was ever written, yet ``release_entry`` ran in the driver's unconditional
# ``finally`` and unlinked whatever marker was present -- so an execution that claimed
# nothing deleted a live peer's claim, after which a third execution read the directory
# as free and cleared it, ``overwrite``'s ``rmtree`` included.
#
# Three properties pinned here: the create is exclusive, the release is
# ownership-checked, and the refresh distinguishes *absent* (restore mine) from
# *foreign* (leave it). That last asymmetry is not a preference -- the activity callback
# legitimately restores a claim someone deleted mid-phase, which
# ``test_trex_run_markers`` asserts.

_MINE = "EXEC-MINE"
_THEIRS = "EXEC-THEIRS"


def _marker(execution_id: str, idle_seconds: float = 60.0):
    return new_inflight(
        execution_id=execution_id,
        host="h",
        pid=1,
        phase="track",
        idle_seconds=idle_seconds,
    )


def test_two_executions_racing_one_entry_leave_one_holder(tmp_path: Path) -> None:
    """The create is exclusive, so the second attempt loses rather than clobbering."""
    assert try_create_inflight(tmp_path, _marker(_MINE)) is True
    assert try_create_inflight(tmp_path, _marker(_THEIRS)) is False

    held = read_inflight(tmp_path)
    assert held is not None
    assert held.execution_id == _MINE


def test_a_release_does_not_delete_a_foreign_claim(tmp_path: Path) -> None:
    """The reuse-hit path wrote no claim, and its release deleted a peer's."""
    write_inflight(tmp_path, _marker(_THEIRS))

    clear_inflight(tmp_path, execution_id=_MINE)

    survivor = read_inflight(tmp_path)
    assert survivor is not None
    assert survivor.execution_id == _THEIRS


def test_a_release_removes_our_own_claim(tmp_path: Path) -> None:
    write_inflight(tmp_path, _marker(_MINE))

    clear_inflight(tmp_path, execution_id=_MINE)

    assert read_inflight(tmp_path) is None


def test_a_refresh_restores_an_absent_claim_but_not_a_foreign_one(
    tmp_path: Path,
) -> None:
    """Absent means ours vanished; foreign means someone else holds it now.

    The activity callback fires on every output line for the whole phase, so it is
    the one thing that must put back a claim deleted underneath a running tool --
    while never re-stamping a directory another execution has taken over.
    """
    mine = _marker(_MINE)
    write_inflight(tmp_path, mine)
    inflight_marker_path(tmp_path).unlink()

    restored = refresh_inflight(tmp_path, mine, 60.0)
    assert restored is not None
    held = read_inflight(tmp_path)
    assert held is not None and held.execution_id == _MINE

    # A peer took it over: leave theirs alone and report that we no longer hold it.
    write_inflight(tmp_path, _marker(_THEIRS))
    assert refresh_inflight(tmp_path, mine, 60.0) is None
    still_theirs = read_inflight(tmp_path)
    assert still_theirs is not None and still_theirs.execution_id == _THEIRS


def test_a_claim_leaves_no_temp_sibling(tmp_path: Path) -> None:
    """The exclusive create must not litter: the sweeper enumerates these dirs."""
    assert try_create_inflight(tmp_path, _marker(_MINE)) is True

    assert [p.name for p in tmp_path.iterdir()] == [inflight_marker_path(tmp_path).name]


def test_a_losing_claim_leaves_no_temp_sibling(tmp_path: Path) -> None:
    assert try_create_inflight(tmp_path, _marker(_MINE)) is True
    assert try_create_inflight(tmp_path, _marker(_THEIRS)) is False

    assert [p.name for p in tmp_path.iterdir()] == [inflight_marker_path(tmp_path).name]


def test_a_claim_without_hard_links_is_still_exclusive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A filesystem that refuses ``link`` falls back to an exclusive create."""

    def refuse_link(source: object, target: object) -> None:
        raise OSError(errno.ENOTSUP, "hard links are not supported", str(target))

    monkeypatch.setattr(os, "link", refuse_link)

    assert try_create_inflight(tmp_path, _marker(_MINE)) is True
    assert try_create_inflight(tmp_path, _marker(_THEIRS)) is False
    held = read_inflight(tmp_path)
    assert held is not None and held.execution_id == _MINE
    assert [p.name for p in tmp_path.iterdir()] == [inflight_marker_path(tmp_path).name]


def _remove_before_each_open(
    monkeypatch: pytest.MonkeyPatch, directory: Path, *, times: int | None = None
) -> list[Path]:
    """Remove the empty *directory* before a file is created in it, *times* or always.

    The directories removed are returned in a list that fills as it happens, and the
    pause between two tries is taken out.
    """
    monkeypatch.setattr(markers, "_DIRECTORY_RETRY_SECONDS", 0.0, raising=False)
    real = os.open
    removed: list[Path] = []

    def open_after_a_removal(path: Path, flags: int, mode: int = 0o777) -> int:
        if Path(path).parent == directory and (times is None or len(removed) < times):
            directory.rmdir()
            removed.append(directory)
        return real(path, flags, mode)

    monkeypatch.setattr(os, "open", open_after_a_removal)
    return removed


def test_a_claim_is_created_in_a_directory_removed_under_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work_dir = tmp_path / "seq"
    removed = _remove_before_each_open(monkeypatch, work_dir, times=2)

    assert try_create_inflight(work_dir, _marker(_MINE)) is True

    assert len(removed) == 2
    assert [p.name for p in work_dir.iterdir()] == [INFLIGHT_MARKER_NAME]


def test_a_claim_is_created_when_nfs_reports_its_directory_stale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """NFS can report ESTALE for a directory that another host removed."""
    monkeypatch.setattr(markers, "_DIRECTORY_RETRY_SECONDS", 0.0)
    real = os.open
    stale: list[Path] = []

    def open_stale_once(path: Path, flags: int, mode: int = 0o777) -> int:
        if not stale:
            stale.append(path)
            raise OSError(errno.ESTALE, os.strerror(errno.ESTALE), str(path))
        return real(path, flags, mode)

    monkeypatch.setattr(os, "open", open_stale_once)

    assert try_create_inflight(tmp_path / "seq", _marker(_MINE)) is True
    assert len(stale) == 1


def test_a_claim_is_created_in_a_directory_that_another_process_made_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The directory is gone when ``Path.mkdir`` checks it and back right after."""
    monkeypatch.setattr(markers, "_DIRECTORY_RETRY_SECONDS", 0.0)
    work_dir = tmp_path / "seq"
    work_dir.mkdir()
    real = Path.is_dir
    made_again: list[Path] = []

    def is_dir_while_it_is_gone(self: Path, *, follow_symlinks: bool = True) -> bool:
        if self != work_dir or made_again:
            return real(self, follow_symlinks=follow_symlinks)
        self.rmdir()
        found = real(self, follow_symlinks=follow_symlinks)
        self.mkdir()
        made_again.append(self)
        return found

    monkeypatch.setattr(Path, "is_dir", is_dir_while_it_is_gone)

    assert try_create_inflight(work_dir, _marker(_MINE)) is True
    assert made_again == [work_dir]


def test_a_claim_whose_directory_never_stays_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    removed = _remove_before_each_open(monkeypatch, tmp_path / "seq")

    with pytest.raises(FileNotFoundError):
        _ = try_create_inflight(tmp_path / "seq", _marker(_MINE))

    assert 1 < len(removed) < 10


@pytest.mark.parametrize("dangling", [False, True])
def test_a_claim_at_a_path_that_is_no_directory_raises_at_once(
    dangling: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work_dir = tmp_path / "seq"
    if dangling:
        work_dir.symlink_to(tmp_path / "absent")
    else:
        _ = work_dir.write_text("a file")
    monkeypatch.setattr(markers.time, "sleep", _refuse_to_wait)

    with pytest.raises(FileExistsError):
        _ = try_create_inflight(work_dir, _marker(_MINE))


@pytest.mark.parametrize("code", [errno.EACCES, errno.EROFS])
def test_a_claim_that_the_filesystem_refuses_raises_at_once(
    code: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(path: Path, *_args: object) -> int:
        raise OSError(code, os.strerror(code), str(path))

    monkeypatch.setattr(os, "open", refuse)
    monkeypatch.setattr(markers.time, "sleep", _refuse_to_wait)

    with pytest.raises(OSError) as caught:
        _ = try_create_inflight(tmp_path / "seq", _marker(_MINE))

    assert caught.value.errno == code


def _refuse_to_wait(_seconds: float) -> None:
    raise AssertionError("a real error was tried again")


def test_a_link_reported_failing_on_a_retransmit_is_a_held_claim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """NFS reports EEXIST for a retransmitted link whose first reply was lost."""
    link = os.link

    def link_then_report_existing(source: str, target: str) -> None:
        link(source, target)
        raise FileExistsError(errno.EEXIST, "file exists", target)

    monkeypatch.setattr(os, "link", link_then_report_existing)

    assert try_create_inflight(tmp_path, _marker(_MINE)) is True
    held = read_inflight(tmp_path)
    assert held is not None and held.execution_id == _MINE
    assert [p.name for p in tmp_path.iterdir()] == [inflight_marker_path(tmp_path).name]


# --- Liveness -------------------------------------------------------------


def test_no_marker_is_free(tmp_path: Path) -> None:
    assert (
        inflight_state(
            None,
            work_dir=tmp_path,
            run_log_base=tmp_path,
            execution_id="EXEC1",
            now=instant(0),
        )
        == "free"
    )


def test_own_claim_is_mine(tmp_path: Path) -> None:
    """Re-entry within one execution is normal, not contention."""
    marker = InflightMarker(
        execution_id="EXEC1",
        host=socket.gethostname(),
        pid=os.getpid(),
        boot_id=current_boot_id(),
        expires_at=instant(-99).isoformat(),
    )

    assert (
        inflight_state(
            marker,
            work_dir=tmp_path,
            run_log_base=tmp_path,
            execution_id="EXEC1",
            now=instant(0),
        )
        == "mine"
    )


@pytest.mark.parametrize("terminal", ["finished", "failed", "cancelled"])
def test_terminal_run_log_orphans_a_future_dated_claim(
    tmp_path: Path, terminal: str
) -> None:
    """The log can prove death, so it outranks an expiry that has not passed."""
    write_run_log(tmp_path, "OTHER", terminal=terminal)
    marker = InflightMarker(execution_id="OTHER", expires_at=instant(3600).isoformat())

    assert (
        inflight_state(
            marker,
            work_dir=tmp_path,
            run_log_base=tmp_path,
            execution_id="EXEC1",
            now=instant(0),
        )
        == "orphaned"
    )


def test_running_run_log_leaves_the_claim_live(tmp_path: Path) -> None:
    write_run_log(tmp_path, "OTHER", terminal=None)
    marker = InflightMarker(execution_id="OTHER", expires_at=instant(3600).isoformat())

    assert (
        inflight_state(
            marker,
            work_dir=tmp_path,
            run_log_base=tmp_path,
            execution_id="EXEC1",
            now=instant(0),
        )
        == "live"
    )


def test_absent_run_log_falls_through_to_the_expiry(tmp_path: Path) -> None:
    """An untracked run writes no log; silence must not read as death."""
    marker = InflightMarker(execution_id="OTHER", expires_at=instant(3600).isoformat())

    assert (
        inflight_state(
            marker,
            work_dir=tmp_path,
            run_log_base=tmp_path,
            execution_id="EXEC1",
            now=instant(0),
        )
        == "live"
    )
    assert (
        inflight_state(
            marker,
            work_dir=tmp_path,
            run_log_base=tmp_path,
            execution_id="EXEC1",
            now=instant(7200),
        )
        == "expired"
    )


def test_a_run_log_that_is_not_utf_8_falls_through_to_the_expiry(
    tmp_path: Path,
) -> None:
    """A damaged log tells nothing about the holder, as an absent one does not."""
    run_log_path(tmp_path, "OTHER").parent.mkdir(parents=True, exist_ok=True)
    run_log_path(tmp_path, "OTHER").write_bytes(b"\xff\xfe\n")
    marker = InflightMarker(execution_id="OTHER", expires_at=instant(3600).isoformat())

    assert (
        inflight_state(
            marker,
            work_dir=tmp_path,
            run_log_base=tmp_path,
            execution_id="EXEC1",
            now=instant(0),
        )
        == "live"
    )
    assert (
        inflight_state(
            marker,
            work_dir=tmp_path,
            run_log_base=tmp_path,
            execution_id="EXEC1",
            now=instant(7200),
        )
        == "expired"
    )


def test_unparseable_expiry_is_expired(tmp_path: Path) -> None:
    """A claim that cannot say when it lapses cannot hold a directory forever."""
    marker = InflightMarker(execution_id="OTHER", expires_at="not-a-timestamp")

    assert (
        inflight_state(
            marker,
            work_dir=tmp_path,
            run_log_base=tmp_path,
            execution_id="EXEC1",
            now=instant(0),
        )
        == "expired"
    )


def test_a_process_counts_as_running_only_when_it_began_by_the_stamp() -> None:
    """A pid reused after a reboot names a process that began after the stamp."""
    now = datetime.datetime.now(UTC).isoformat()

    assert process_running_since(os.getpid(), now)
    assert not process_running_since(os.getpid(), "2000-01-01T00:00:00+00:00")
    assert process_running_since(os.getpid(), "not-a-timestamp")
    assert not process_running_since(0, now)


def test_an_exited_child_that_is_not_reaped_is_not_running() -> None:
    """A zombie has exited, and its pid still answers signal 0."""
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    try:
        assert process_running(os.getpid())
        wait_for(
            lambda: not process_running(child.pid),
            60.0,
            "an exited child read as running before it was reaped",
        )
        assert not process_running_since(child.pid, "not-a-timestamp")
    finally:
        _ = child.wait(timeout=CHILD_TIMEOUT_SECONDS)


# --- The pid namespace of a claim ------------------------------------------

HERE_NAMESPACE = "pid:[4026531836]"
OTHER_NAMESPACE = "pid:[4026532999]"


def _claim_of_this_process(*, pid_ns: str) -> InflightMarker:
    return InflightMarker(
        execution_id="EXEC1",
        host=socket.gethostname(),
        pid=os.getpid(),
        boot_id=current_boot_id(),
        pid_ns=pid_ns,
        started_at="2026-12-18T09:00:00+00:00",
    )


def test_a_claim_records_the_pid_namespace_of_its_writer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    in_pid_namespace(monkeypatch, HERE_NAMESPACE)

    marker = new_inflight(
        execution_id="EXEC1",
        host=socket.gethostname(),
        pid=os.getpid(),
        phase=None,
        idle_seconds=0.0,
    )

    assert marker.pid_ns == HERE_NAMESPACE
    assert InflightMarker.model_validate_json(marker.model_dump_json()) == marker


def test_a_claim_written_without_a_pid_namespace_reads_it_empty() -> None:
    assert InflightMarker.model_validate_json('{"execution_id": "E"}').pid_ns == ""


def test_a_claim_of_this_process_with_its_namespace_recorded_is_this_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    in_pid_namespace(monkeypatch, HERE_NAMESPACE)
    marker = _claim_of_this_process(pid_ns=HERE_NAMESPACE)

    assert names_this_process(marker, "EXEC1")
    assert same_process(marker, marker)


def test_a_claim_of_another_pid_namespace_is_not_this_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two containers share a host name and boot, and each may run mosaic as pid 1."""
    in_pid_namespace(monkeypatch, HERE_NAMESPACE)
    other = _claim_of_this_process(pid_ns=OTHER_NAMESPACE)

    assert not names_this_process(other, "EXEC1")
    assert not same_process(other, _claim_of_this_process(pid_ns=HERE_NAMESPACE))


@pytest.mark.parametrize("here", [HERE_NAMESPACE, ""], ids=["read", "unreadable"])
def test_a_claim_without_a_pid_namespace_matches_as_it_did(
    monkeypatch: pytest.MonkeyPatch, here: str
) -> None:
    in_pid_namespace(monkeypatch, here)
    unrecorded = _claim_of_this_process(pid_ns="")

    assert names_this_process(unrecorded, "EXEC1")
    assert same_process(unrecorded, _claim_of_this_process(pid_ns=OTHER_NAMESPACE))


def test_a_reader_with_no_namespace_matches_a_recorded_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    in_pid_namespace(monkeypatch, "")
    recorded = _claim_of_this_process(pid_ns=OTHER_NAMESPACE)

    assert names_this_process(recorded, "EXEC1")


def test_a_takeover_token_does_not_name_the_pid_namespace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The token names the claim by host, pid, boot and claim time, as before."""
    in_pid_namespace(monkeypatch, HERE_NAMESPACE)
    held = _claim_of_this_process(pid_ns=HERE_NAMESPACE)
    write_inflight(tmp_path, held)
    taker = held.model_copy(update={"pid": held.pid + 1})

    assert take_over(tmp_path, held, taker) == "mine"
    assert take_over(tmp_path, held.model_copy(update={"pid_ns": ""}), taker) == "live"


@pytest.mark.parametrize(
    ("recorded", "other", "agree"),
    [
        (HERE_NAMESPACE, HERE_NAMESPACE, True),
        (HERE_NAMESPACE, OTHER_NAMESPACE, False),
        ("", OTHER_NAMESPACE, True),
        (HERE_NAMESPACE, "", True),
        ("", "", True),
    ],
)
def test_two_pid_namespaces_agree_unless_both_are_recorded_and_differ(
    recorded: str, other: str, agree: bool
) -> None:
    assert pid_namespaces_agree(recorded, other) is agree


# --- A takeover between a refresh's read and its write ---------------------


def test_a_takeover_between_a_refreshs_read_and_write_is_not_undone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The holder resumed after its read of the claim, and a taker replaced it."""
    holder = _marker(_MINE)
    taker = taker_of(holder)
    write_inflight(tmp_path, holder)
    real_write = markers.write_inflight

    def taken_before_the_write(
        work_dir: Path,
        marker: InflightMarker,
        *,
        claim_name: str = INFLIGHT_MARKER_NAME,
    ) -> None:
        assert take_over(work_dir, holder, taker, claim_name=claim_name) == "mine"
        real_write(work_dir, marker, claim_name=claim_name)

    monkeypatch.setattr(markers, "write_inflight", taken_before_the_write)

    assert refresh_inflight(tmp_path, holder, 60.0) is None
    monkeypatch.setattr(markers, "write_inflight", real_write)

    refreshed = refresh_inflight(tmp_path, taker, 60.0)
    assert refreshed is not None and refreshed.pid == taker.pid
    on_disk = read_inflight(tmp_path)
    assert on_disk is not None and on_disk.pid == taker.pid


def test_a_refresh_leaves_a_claim_alone_when_a_token_names_its_process(
    tmp_path: Path,
) -> None:
    """A taker holds or held the directory, so the holder re-stamps nothing."""
    holder = _marker(_MINE)
    write_inflight(tmp_path, holder)
    assert take_over(tmp_path, holder, taker_of(holder)) == "mine"
    write_inflight(tmp_path, holder)

    assert refresh_inflight(tmp_path, holder, 900.0, now=instant(1000)) is None
    assert read_inflight(tmp_path) == holder

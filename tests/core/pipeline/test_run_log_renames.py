"""The run logs that follow a renamed run."""

from __future__ import annotations

import os
import socket
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

import pytest

import mosaic.core.pipeline.run_log_renames as run_log_renames
from mosaic.core.pipeline.rename_history import RenameEntry
from mosaic.core.pipeline.run_log_renames import RunLogs
from mosaic.runlog import (
    JsonlRunLog,
    RunLogSnapshot,
    read_run,
    run_log_dir,
    run_log_path,
)
from tests.helpers import exited_pid, make_logs_unwritable

OLD = "0.1-aaaa"
NEW = "0.1-bbbb"
NEWER = "0.1-cccc"


def _rename(
    old: str = OLD,
    new: str = NEW,
    *,
    kind: str = "features",
    storage: str = "speed",
) -> RenameEntry:
    return RenameEntry(
        kind=kind,
        storage=storage,
        old_run_id=old,
        new_run_id=new,
        renamed_at=datetime(2026, 5, 1, 12, tzinfo=UTC),
        mosaic_version="0.1.0",
    )


def _log(base: Path, execution_id: str) -> JsonlRunLog:
    return JsonlRunLog(run_log_path(base, execution_id), execution_id)


def _write(
    base: Path,
    execution_id: str,
    *,
    kind: str = "feature",
    target: str = "speed",
    run_id: str = OLD,
    tracks_variants: Sequence[str] = (),
) -> Path:
    """Write the log of a finished attempt."""
    with _log(base, execution_id) as log:
        log.started(kind=kind, target=target)
        log.set_run_id(run_id)
        if tracks_variants:
            log.tracks_variant(tracks_variants)
        log.finished()
    return run_log_path(base, execution_id)


def _snapshot(base: Path, execution_id: str) -> RunLogSnapshot:
    snapshot = read_run(run_log_dir(base), execution_id)
    assert snapshot is not None
    return snapshot


def _run_id(base: Path, execution_id: str) -> str:
    return _snapshot(base, execution_id)["run_id"]


def _follow(logs: RunLogs, rename: RenameEntry | None = None, *, op: str = "") -> None:
    logs.follow(rename or _rename(), op=op, tracks_read=None)


def test_a_finished_feature_log_takes_the_new_id(tmp_path: Path) -> None:
    path = _write(tmp_path, "E1")
    before = _snapshot(tmp_path, "E1")

    _follow(RunLogs.read(tmp_path))

    after = _snapshot(tmp_path, "E1")
    assert after["run_id"] == NEW
    assert after["heartbeat_at"] == before["heartbeat_at"]
    last = path.read_text(encoding="utf-8").splitlines()[-1]
    assert last == (
        '{"ev": "run_id", "run_id": "0.1-bbbb", "renamed_from": "0.1-aaaa", '
        '"renamed_at": "2026-05-01T12:00:00+00:00"}'
    )


def test_logs_that_the_rename_does_not_name_stay_byte_identical(
    tmp_path: Path,
) -> None:
    other_storage = _write(tmp_path, "OTHER_STORAGE", target="heading")
    other_run = _write(tmp_path, "OTHER_RUN", run_id=NEWER)
    with _log(tmp_path, "LIVE") as log:
        log.started(
            kind="feature",
            target="speed",
            host=socket.gethostname(),
            pid=os.getpid(),
        )
        log.set_run_id(OLD)
    with _log(tmp_path, "RESUMED") as log:
        log.started(kind="feature", target="speed")
        log.set_run_id(OLD)
        log.failed('{"type": "ValueError", "message": "first"}')
    with _log(tmp_path, "RESUMED") as log:
        log.started(
            kind="feature",
            target="speed",
            host=socket.gethostname(),
            pid=os.getpid(),
        )
    with _log(tmp_path, "UNSTARTED") as log:
        log.set_run_id(OLD)
    untouched = [
        other_storage,
        other_run,
        *(run_log_path(tmp_path, name) for name in ("LIVE", "RESUMED", "UNSTARTED")),
    ]
    before = [path.read_bytes() for path in untouched]

    _follow(RunLogs.read(tmp_path))

    assert [path.read_bytes() for path in untouched] == before


def test_a_dead_log_that_ends_mid_line_takes_the_new_id(tmp_path: Path) -> None:
    with _log(tmp_path, "E1") as log:
        log.started(
            kind="feature",
            target="speed",
            host=socket.gethostname(),
            pid=exited_pid(),
        )
        log.set_run_id(OLD)
    with run_log_path(tmp_path, "E1").open("a", encoding="utf-8") as file:
        _ = file.write('{"ev": "heart')

    _follow(RunLogs.read(tmp_path))

    assert _run_id(tmp_path, "E1") == NEW


@pytest.mark.parametrize(
    ("kind", "op"),
    [
        ("tracks", "convert-tracks"),
        ("tracks", "resample-tracks"),
        ("labels", "convert-labels"),
    ],
)
def test_tracks_and_labels_match_the_op_of_a_log_whatever_its_target(
    tmp_path: Path, kind: str, op: str
) -> None:
    _ = _write(tmp_path, "PLAIN", kind=op, target="anything")
    _ = _write(tmp_path, "REPUBLISH", kind=op, target=f"{op}-republish")
    other_run = _write(tmp_path, "OTHER_RUN", kind=op, target=op, run_id=NEWER)
    other_op = _write(tmp_path, "OTHER_OP", kind="train-pose", target=op)
    feature = _write(tmp_path, "FEATURE", target=op)
    untouched = [other_run, other_op, feature]
    before = [path.read_bytes() for path in untouched]

    _follow(RunLogs.read(tmp_path), _rename(kind=kind, storage=""), op=op)

    assert _run_id(tmp_path, "PLAIN") == NEW
    assert _run_id(tmp_path, "REPUBLISH") == NEW
    assert [path.read_bytes() for path in untouched] == before


@pytest.mark.parametrize(
    ("kind", "op"),
    [
        ("tracks", "infer-pose"),
        ("tracks", "convert-tracks"),
        ("labels", "convert-labels"),
    ],
)
def test_the_log_of_a_cached_step_takes_the_new_id(
    tmp_path: Path, kind: str, op: str
) -> None:
    for execution_id, target in (("CACHED", op), ("OTHER", "train-pose")):
        with _log(tmp_path, execution_id) as log:
            log.started(kind="op", target=target, host=socket.gethostname())
            log.set_run_id(OLD)
            log.cache_hit()
            log.set_total(2)
            log.heartbeat(2, 2)
            log.entries_written(2)
            log.finished()
    other = run_log_path(tmp_path, "OTHER").read_bytes()

    _follow(RunLogs.read(tmp_path), _rename(kind=kind, storage=""), op=op)

    assert _run_id(tmp_path, "CACHED") == NEW
    assert run_log_path(tmp_path, "OTHER").read_bytes() == other


def test_a_second_rename_finds_a_log_by_the_id_the_first_one_wrote(
    tmp_path: Path,
) -> None:
    _ = _write(tmp_path, "E1")
    logs = RunLogs.read(tmp_path)
    # Written after the read, so a second read of the directory would find it.
    later = _write(tmp_path, "LATER", run_id=NEW)
    before = later.read_bytes()

    _follow(logs, _rename(OLD, NEW))
    _follow(logs, _rename(NEW, NEWER))

    assert _run_id(tmp_path, "E1") == NEWER
    assert later.read_bytes() == before


def test_a_dataset_without_run_logs_follows_a_rename(tmp_path: Path) -> None:
    _follow(RunLogs.read(tmp_path))

    assert not run_log_dir(tmp_path).exists()


def _moved(read: Sequence[str], since: datetime | None) -> Sequence[str]:
    assert since is not None
    return ["tracks-new" if variant == "tracks-old" else variant for variant in read]


def test_the_tracks_versions_of_a_log_are_written_before_its_id(
    tmp_path: Path,
) -> None:
    path = _write(tmp_path, "E1", tracks_variants=["tracks-old", "kept"])

    RunLogs.read(tmp_path).follow(_rename(), op="", tracks_read=_moved)

    snapshot = _snapshot(tmp_path, "E1")
    assert (snapshot["tracks_variant"], snapshot["run_id"]) == ("kept,tracks-new", NEW)
    tracks, run_id = path.read_text(encoding="utf-8").splitlines()[-2:]
    assert tracks == '{"ev": "tracks_variant", "tracks_variant": "kept,tracks-new"}'
    assert run_id.startswith('{"ev": "run_id"')


def test_a_tracks_list_that_does_not_change_is_not_written_again(
    tmp_path: Path,
) -> None:
    path = _write(tmp_path, "E1", tracks_variants=["kept"])
    lines = len(path.read_text(encoding="utf-8").splitlines())

    RunLogs.read(tmp_path).follow(_rename(), op="", tracks_read=_moved)

    assert len(path.read_text(encoding="utf-8").splitlines()) == lines + 1


def test_a_stop_between_the_two_lines_is_finished_by_a_second_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _ = _write(tmp_path, "E1", tracks_variants=["tracks-old"])
    append = run_log_renames.append_to_ended_log

    def stop_before_the_id(path: Path, record: Mapping[str, object]) -> None:
        if record["ev"] == "run_id":
            raise OSError("stopped")
        append(path, record)

    with monkeypatch.context() as patched:
        patched.setattr(run_log_renames, "append_to_ended_log", stop_before_the_id)
        with pytest.raises(OSError, match="stopped"):
            RunLogs.read(tmp_path).follow(_rename(), op="", tracks_read=_moved)
    assert _run_id(tmp_path, "E1") == OLD

    RunLogs.read(tmp_path).follow(_rename(), op="", tracks_read=_moved)

    snapshot = _snapshot(tmp_path, "E1")
    assert (snapshot["tracks_variant"], snapshot["run_id"]) == ("tracks-new", NEW)


def _make_unreadable(monkeypatch: pytest.MonkeyPatch, log: Path) -> None:
    """Refuse each read of *log*, as a mount or a permission does."""
    read_bytes = Path.read_bytes

    def refuse(path: Path) -> bytes:
        if path == log:
            raise PermissionError(f"refused: {path}")
        return read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", refuse)


def test_a_log_that_cannot_be_read_is_an_error_of_each_rename_that_follows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _write(tmp_path, "E1")

    with monkeypatch.context() as patched:
        _make_unreadable(patched, path)
        logs = RunLogs.read(tmp_path)
        with pytest.raises(PermissionError, match="refused"):
            _follow(logs)
        with pytest.raises(PermissionError, match="refused"):
            _follow(logs)
    _follow(logs)

    assert _run_id(tmp_path, "E1") == NEW


@pytest.mark.parametrize("failing", ["read", "write"])
@pytest.mark.parametrize(
    ("kind", "op"),
    [("features", ""), ("tracks", "convert-tracks"), ("labels", "convert-labels")],
)
def test_a_log_that_fails_does_not_hold_up_the_next(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    kind: str,
    op: str,
    failing: str,
) -> None:
    log_kind, target = ("feature", "speed") if kind == "features" else (op, op)
    first = _write(tmp_path, "AAA", kind=log_kind, target=target)
    _ = _write(tmp_path, "BBB", kind=log_kind, target=target)
    rename = _rename(kind=kind, storage="speed" if kind == "features" else "")

    with monkeypatch.context() as patched:
        if failing == "read":
            _make_unreadable(patched, first)
        else:
            make_logs_unwritable(patched, first)
        with pytest.raises(OSError, match="AAA"):
            _follow(RunLogs.read(tmp_path), rename, op=op)

    assert _run_id(tmp_path, "BBB") == NEW
    assert _run_id(tmp_path, "AAA") == OLD


def test_a_matched_log_that_cannot_be_read_again_is_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _write(tmp_path, "E1")
    logs = RunLogs.read(tmp_path)

    with monkeypatch.context() as patched:
        _make_unreadable(patched, path)
        with pytest.raises(PermissionError, match="refused"):
            _follow(logs)
    _follow(RunLogs.read(tmp_path))

    assert _run_id(tmp_path, "E1") == NEW


def test_a_matched_log_that_was_removed_since_the_read_is_skipped(
    tmp_path: Path,
) -> None:
    path = _write(tmp_path, "E1")
    logs = RunLogs.read(tmp_path)
    path.unlink()

    _follow(logs)

    assert not path.exists()


def test_a_log_that_is_resumed_after_the_read_stays_unchanged(
    tmp_path: Path,
) -> None:
    path = _write(tmp_path, "E1")
    logs = RunLogs.read(tmp_path)
    with _log(tmp_path, "E1") as log:
        log.started(
            kind="feature",
            target="speed",
            host=socket.gethostname(),
            pid=os.getpid(),
        )
    before = path.read_bytes()

    _follow(logs)

    assert path.read_bytes() == before


def test_a_log_that_names_another_run_after_the_read_stays_unchanged(
    tmp_path: Path,
) -> None:
    path = _write(tmp_path, "E1")
    logs = RunLogs.read(tmp_path)
    with _log(tmp_path, "E1") as log:
        log.set_run_id(NEWER)
    before = path.read_bytes()

    _follow(logs)

    assert path.read_bytes() == before

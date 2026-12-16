"""The temporary files of atomic writes name their writer, and a run removes the orphans.

A process killed in a write runs no handler and leaves its hidden temporary file in
the run root. The file's name carries the attempt or the process that wrote it, so
the sweep at the start of a run removes the file of a writer that is gone and leaves
the file of a write that is still running.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

import mosaic
from mosaic.core.pipeline import atomic_temps
from mosaic.core.pipeline._utils import atomic_write
from mosaic.core.pipeline.atomic_temps import (
    UNNAMED_TEMP_MIN_AGE_SECONDS,
    AttemptWriter,
    ProcessWriter,
    parse_atomic_temp,
    process_writer,
    sweep_atomic_temps,
    writing_attempt,
)
from mosaic.core.pipeline.entry_pool import EntryPool
from mosaic.core.pipeline.markers import is_atomic_temp
from mosaic.core.pipeline.parallelism import ParallelMode
from mosaic.runlog import now_iso
from tests.helpers import (
    CHILD_TIMEOUT_SECONDS,
    LONG_AGO,
    calms21_dataset,
    exited_pid,
    read_line,
    started_line,
    write_run_log,
)

_ATTEMPT_A = "01J0000000000000000000AAAA"
_ATTEMPT_B = "01J0000000000000000000BBBB"
_TOKEN = "ab12cd34"

_WRITES_THEN = """
import os, signal, sys
from pathlib import Path
from mosaic.core.pipeline._utils import atomic_write

def fill(temp):
    temp.write_bytes(b"partial")
    {action}

atomic_write(Path(sys.argv[1]) / "g__s1.parquet", fill)
"""
_KILLED = _WRITES_THEN.format(action="os.kill(os.getpid(), signal.SIGKILL)")
_HELD = _WRITES_THEN.format(action='print("writing", flush=True); sys.stdin.readline()')


def _environment() -> dict[str, str]:
    """This process's environment, importing this process's ``mosaic``."""
    source = str(Path(mosaic.__file__).parent.parent)
    inherited = os.environ.get("PYTHONPATH")
    path = source if not inherited else os.pathsep.join([source, inherited])
    return {**os.environ, "PYTHONPATH": path}


def _temps(directory: Path) -> list[Path]:
    return sorted(path for path in directory.iterdir() if is_atomic_temp(path.name))


def _logged(base_dir: Path, attempt: str, *, last_line_at: str, ended: bool) -> None:
    """Write the run-log of *attempt*, a process on another host."""
    lines = [started_line(batch="array-1", rows_file="x.jsonl", at=last_line_at)]
    if ended:
        lines.append({"t": last_line_at, "ev": "finished"})
    _ = write_run_log(base_dir, attempt, lines)


def _temp_of(directory: Path, writer: str, stem: str = "g__s1") -> Path:
    path = directory / f".{stem}-{writer}-{_TOKEN}.tmp"
    _ = path.write_bytes(b"partial")
    return path


def leave_a_temp(directory: Path, number: int) -> int:
    """Leave the temporary file that a write of this worker killed in its fill would."""
    prefix = atomic_temps.atomic_temp_prefix(f"g__s{number}")
    _ = (directory / f"{prefix}{number:08d}.tmp").write_bytes(b"partial")
    return number


def _raise(_tag: int, exc: Exception) -> None:
    raise exc


def _temp_in_write(directory: Path) -> Path:
    """The temporary file that ``atomic_write`` hands its writer, from this context."""
    seen: list[Path] = []
    atomic_write(directory / "g__s1.parquet", seen.append)
    # ``seen`` holds the path the writer was handed; the write renamed it away.
    return seen[0]


# --- The name carries the writer ---------------------------------------------------


def test_a_temporary_file_names_the_process_that_writes_it(tmp_path: Path) -> None:
    temp = _temp_in_write(tmp_path)

    assert is_atomic_temp(temp.name)
    writer = parse_atomic_temp(temp.name)
    assert isinstance(writer, ProcessWriter)
    assert writer.pid == os.getpid()
    assert f"-{process_writer()}-" in temp.name


def test_a_temporary_file_names_the_attempt_that_writes_it(tmp_path: Path) -> None:
    with writing_attempt(_ATTEMPT_A):
        temp = _temp_in_write(tmp_path)

    assert is_atomic_temp(temp.name)
    assert parse_atomic_temp(temp.name) == AttemptWriter(_ATTEMPT_A)


def test_an_attempt_id_that_holds_a_dash_is_read_whole(tmp_path: Path) -> None:
    with writing_attempt("shard-a-1"):
        temp = _temp_in_write(tmp_path)

    assert parse_atomic_temp(temp.name) == AttemptWriter("shard-a-1")


def test_an_execution_id_a_name_cannot_carry_names_the_process(tmp_path: Path) -> None:
    with writing_attempt("run~one/two"):
        temp = _temp_in_write(tmp_path)

    assert isinstance(parse_atomic_temp(temp.name), ProcessWriter)


def test_a_long_stem_still_fits_in_a_file_name(tmp_path: Path) -> None:
    seen: list[Path] = []

    atomic_write(tmp_path / f"{'s' * 200}.parquet", seen.append)

    assert len(seen[0].name) < 255
    assert isinstance(parse_atomic_temp(seen[0].name), ProcessWriter)


@pytest.mark.parametrize(
    "boot", ["linux:0a1b2c3d-0000-4000-8000-123456789abc", "boot:1700000000", ""]
)
def test_the_tag_of_a_process_holds_no_character_a_file_name_cannot_hold(
    boot: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(atomic_temps, "current_boot_id", lambda: boot)
    reserved = set('<>:"/\\|?*')

    for name in (process_writer(), atomic_temps.atomic_temp_prefix("g__s1")):
        assert not reserved & set(name)
    written = parse_atomic_temp(
        f"{atomic_temps.atomic_temp_prefix('g__s1')}{_TOKEN}.tmp"
    )
    assert isinstance(written, ProcessWriter)
    assert written.boot == boot


def test_a_name_of_an_older_version_names_no_writer() -> None:
    assert parse_atomic_temp(".g__s1-k3j4h5g6.tmp") is None
    assert parse_atomic_temp("..mosaic-inflight.json-4242-ab12cd34.tmp") is None


# --- A killed worker, then the next run --------------------------------------------


def test_the_next_run_removes_the_temporary_file_of_a_killed_worker_and_keeps_a_live_one(
    tmp_path: Path,
) -> None:
    killed_root = tmp_path / "killed"
    killed_root.mkdir()
    killed = subprocess.run(
        [sys.executable, "-c", _KILLED, str(killed_root)],
        env=_environment(),
        check=False,
        timeout=CHILD_TIMEOUT_SECONDS,
    )
    assert killed.returncode == -9
    [orphan] = _temps(killed_root)
    # The concurrent writer shares the run root with the orphan.
    with subprocess.Popen(
        [sys.executable, "-c", _HELD, str(killed_root)],
        env=_environment(),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as live:
        try:
            assert read_line(live).strip() == "writing"
            before = _temps(killed_root)
            assert orphan in before and len(before) == 2
            [concurrent] = [path for path in before if path != orphan]

            removed = sweep_atomic_temps(killed_root, tmp_path)

            assert removed == 1
            assert _temps(killed_root) == [concurrent]
        finally:
            assert live.stdin is not None
            _ = live.stdin.write("\n")
            live.stdin.close()
            _ = live.wait(timeout=CHILD_TIMEOUT_SECONDS)
    assert _temps(killed_root) == []
    assert (killed_root / "g__s1.parquet").read_bytes() == b"partial"


def test_a_process_that_exited_leaves_a_temporary_file_that_the_sweep_removes(
    tmp_path: Path,
) -> None:
    gone = _temp_of(tmp_path, process_writer(exited_pid()))

    assert sweep_atomic_temps(tmp_path, tmp_path) == 1
    assert not gone.exists()


def test_the_sweep_keeps_the_temporary_file_of_the_process_that_sweeps(
    tmp_path: Path,
) -> None:
    mine = _temp_in_write(tmp_path)
    _ = mine.write_bytes(b"in flight")

    assert sweep_atomic_temps(tmp_path, tmp_path) == 0
    assert mine.exists()


def test_a_process_that_began_after_the_file_was_written_is_not_its_writer(
    tmp_path: Path,
) -> None:
    mine = _temp_in_write(tmp_path)
    _ = mine.write_bytes(b"left by a process that had this pid")
    long_ago = time.time() - 3600
    os.utime(mine, (long_ago, long_ago))

    assert sweep_atomic_temps(tmp_path, tmp_path) == 1
    assert not mine.exists()


def test_the_sweep_removes_the_temporary_file_of_an_earlier_boot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(atomic_temps, "current_boot_id", lambda: "linux:old-boot")
    old = _temp_in_write(tmp_path)
    _ = old.write_bytes(b"left before a reboot")
    monkeypatch.setattr(atomic_temps, "current_boot_id", lambda: "linux:new-boot")

    assert sweep_atomic_temps(tmp_path, tmp_path) == 1
    assert not old.exists()


def test_the_sweep_keeps_the_temporary_file_of_a_process_on_another_host(
    tmp_path: Path,
) -> None:
    boot = atomic_temps.current_boot_id().replace(":", "_")
    elsewhere = _temp_of(tmp_path, f"p~{exited_pid()}.{boot}.0123456789ab")

    assert sweep_atomic_temps(tmp_path, tmp_path) == 0
    assert elsewhere.exists()


# --- An attempt's temporary files, by its run-log ----------------------------------


def test_the_sweep_removes_the_temporary_file_of_an_attempt_that_ended(
    tmp_path: Path,
) -> None:
    _logged(tmp_path, _ATTEMPT_A, last_line_at=now_iso(), ended=True)
    gone = _temp_of(tmp_path, f"a~{_ATTEMPT_A}")

    assert sweep_atomic_temps(tmp_path, tmp_path, _ATTEMPT_B) == 1
    assert not gone.exists()


def test_the_sweep_removes_the_temporary_file_of_an_attempt_whose_process_is_dead(
    tmp_path: Path,
) -> None:
    _logged(tmp_path, _ATTEMPT_A, last_line_at=LONG_AGO, ended=False)
    gone = _temp_of(tmp_path, f"a~{_ATTEMPT_A}")

    assert sweep_atomic_temps(tmp_path, tmp_path, _ATTEMPT_B) == 1
    assert not gone.exists()


def test_the_sweep_keeps_the_temporary_file_of_an_attempt_that_is_running(
    tmp_path: Path,
) -> None:
    _logged(tmp_path, _ATTEMPT_A, last_line_at=now_iso(), ended=False)
    live = _temp_of(tmp_path, f"a~{_ATTEMPT_A}")

    assert sweep_atomic_temps(tmp_path, tmp_path, _ATTEMPT_B) == 0
    assert live.exists()


def test_the_sweep_keeps_the_temporary_file_of_an_attempt_whose_run_log_is_not_visible(
    tmp_path: Path,
) -> None:
    unseen = _temp_of(tmp_path, f"a~{_ATTEMPT_A}")

    assert sweep_atomic_temps(tmp_path, tmp_path, _ATTEMPT_B) == 0
    assert unseen.exists()


def test_the_sweep_removes_the_temporary_file_of_the_attempt_that_sweeps(
    tmp_path: Path,
) -> None:
    _logged(tmp_path, _ATTEMPT_A, last_line_at=now_iso(), ended=False)
    own = _temp_of(tmp_path, f"a~{_ATTEMPT_A}")

    assert sweep_atomic_temps(tmp_path, tmp_path, _ATTEMPT_A) == 1
    assert not own.exists()


# --- Pool workers carry the attempt ------------------------------------------------


@pytest.mark.parametrize("mode", ["thread", "process"])
def test_the_workers_of_an_attempt_name_it_and_a_later_attempt_sweeps_their_temporary_files(
    tmp_path: Path, mode: ParallelMode
) -> None:
    with writing_attempt(_ATTEMPT_A):
        pool = EntryPool[int, int](
            workers=2, mode=mode, on_result=lambda _tag, _result: None, on_error=_raise
        )
        for number in range(4):
            pool.submit(number, leave_a_temp, tmp_path, number)
        pool.finish()

    temps = _temps(tmp_path)
    assert len(temps) == 4
    assert {parse_atomic_temp(path.name) for path in temps} == {
        AttemptWriter(_ATTEMPT_A)
    }
    _logged(tmp_path, _ATTEMPT_A, last_line_at=LONG_AGO, ended=False)
    assert sweep_atomic_temps(tmp_path, tmp_path, _ATTEMPT_B) == 4
    assert _temps(tmp_path) == []


@pytest.mark.parametrize("mode", ["thread", "process"])
def test_the_workers_of_no_attempt_name_their_process(
    tmp_path: Path, mode: ParallelMode
) -> None:
    pool = EntryPool[int, int](
        workers=2, mode=mode, on_result=lambda _tag, _result: None, on_error=_raise
    )
    for number in range(2):
        pool.submit(number, leave_a_temp, tmp_path, number)
    pool.finish()

    writers = [parse_atomic_temp(path.name) for path in _temps(tmp_path)]
    assert len(writers) == 2
    assert all(isinstance(writer, ProcessWriter) for writer in writers)


# --- Files of no named writer ------------------------------------------------------


def test_the_sweep_keeps_a_young_temporary_file_that_names_no_writer(
    tmp_path: Path,
) -> None:
    young = tmp_path / ".g__s1-k3j4h5g6.tmp"
    _ = young.write_bytes(b"partial")

    assert sweep_atomic_temps(tmp_path, tmp_path) == 0
    assert young.exists()


def test_the_sweep_removes_an_old_temporary_file_that_names_no_writer(
    tmp_path: Path,
) -> None:
    old = tmp_path / ".g__s1-k3j4h5g6.tmp"
    _ = old.write_bytes(b"partial")
    stale = time.time() - UNNAMED_TEMP_MIN_AGE_SECONDS - 60
    os.utime(old, (stale, stale))

    assert sweep_atomic_temps(tmp_path, tmp_path) == 1
    assert not old.exists()


def test_the_sweep_leaves_every_other_file_and_a_missing_directory_alone(
    tmp_path: Path,
) -> None:
    kept = [tmp_path / "g__s1.parquet", tmp_path / ".hidden", tmp_path / "x.tmp"]
    for path in kept:
        _ = path.write_bytes(b"x")
    stale = time.time() - UNNAMED_TEMP_MIN_AGE_SECONDS - 60
    for path in kept:
        os.utime(path, (stale, stale))

    assert sweep_atomic_temps(tmp_path, tmp_path) == 0
    assert all(path.exists() for path in kept)
    assert sweep_atomic_temps(tmp_path / "absent", tmp_path) == 0


# --- The sweep at the start of a conversion --------------------------------------


def test_a_conversion_removes_the_orphan_temporary_files_of_its_variant(
    tmp_path: Path,
) -> None:
    ds = calms21_dataset(tmp_path / "ds", {"train": {"a": {"s1": 4}}})
    _ = ds.convert_all_tracks()
    [table] = ds.get_root("tracks").rglob("*.parquet")
    dead = process_writer(exited_pid())
    orphan = _temp_of(table.parent, dead)
    elsewhere = _temp_of(ds.get_root("tracks"), dead)

    _ = ds.convert_all_tracks()

    assert not orphan.exists()
    assert elsewhere.exists()

"""Scratch files of converted tables, and the removal of those that a kill left.

Every process here has a temporary directory of the test's own, so no test reads or
removes the scratch directory of another process of the machine. A child gets it
through ``TMPDIR``, and this process by resetting ``tempfile.tempdir``.
"""

from __future__ import annotations

import errno
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path

import pytest

from mosaic.core.pipeline.atomic_temps import parse_process_writer, process_writer
from mosaic.core.pipeline.track_scratch import (
    ScratchUnavailable,
    scratch_table,
    scratch_unavailable,
)
from tests.helpers import (
    CHILD_TIMEOUT_SECONDS,
    child_environment,
    exited_pid,
    read_line,
    run_child,
    run_fresh,
)

_PREFIX = "mosaic-tracks-"

_CHILD = """
import os, sys, tempfile, threading
import pandas as pd
from mosaic.core.pipeline import atomic_temps
from mosaic.core.pipeline._utils import atomic_write
from mosaic.core.pipeline.track_scratch import ScratchUnavailable, scratch_table
from mosaic.core.pipeline.writers import write_parquet_atomic

def wait():
    sys.stdin.readline()

def use():
    with scratch_table():
        pass

def hold_in_write():
    with scratch_table() as table:
        def fill(temp):
            temp.write_bytes(b"partial")
            print(table, flush=True)
            wait()
        atomic_write(table, fill)

def hold_in_read():
    with scratch_table() as table:
        write_parquet_atomic(pd.DataFrame({"frame": [1, 2, 3]}), table)
        with table.open("rb") as stream:
            _ = stream.read(4)
            print(table, flush=True)
            wait()
            _ = stream.read()
        print(len(pd.read_parquet(table)), flush=True)

def use_on_go():
    print("ready", flush=True)
    wait()
    use()

def use_as_another_user():
    own = os.getuid()
    os.getuid = lambda: own + 1
    use()

def use_twice_around_a_left_directory():
    use()
    os.mkdir(sys.argv[2])
    use()

def use_in_boot():
    atomic_temps.current_boot_id = lambda: sys.argv[2]
    use()

def use_after_clock_step():
    import psutil._pslinux as linux
    real = linux.boot_time
    linux.boot_time = lambda: real() + float(sys.argv[2])
    linux.BOOT_TIME = None
    use()

def print_root():
    try:
        with scratch_table() as table:
            print(table.parent.parent)
            print(tempfile.gettempdir())
    except ScratchUnavailable as error:
        print("refused:", error)

def use_from_threads():
    count = 16
    start, held = threading.Barrier(count), threading.Barrier(count)
    kept = []

    def work():
        start.wait()
        with scratch_table() as table:
            table.write_bytes(b"own")
            held.wait()
            kept.append(table.read_bytes() == b"own")

    threads = [threading.Thread(target=work) for _ in range(count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    print(len(kept) if all(kept) else 0, flush=True)

{"use": use, "hold_in_write": hold_in_write, "hold_in_read": hold_in_read,
 "use_on_go": use_on_go, "use_as_another_user": use_as_another_user,
 "use_from_threads": use_from_threads, "use_in_boot": use_in_boot,
 "use_after_clock_step": use_after_clock_step, "print_root": print_root,
 "use_twice_around_a_left_directory": use_twice_around_a_left_directory,
}[sys.argv[1]]()
"""

_FORKS = """
import os, sys
from pathlib import Path
from mosaic.core.pipeline.track_scratch import scratch_table

def forked(work):
    pid = os.fork()
    if pid == 0:
        try:
            work()
        except BaseException:
            os._exit(1)
        os._exit(0)
    return os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])

with scratch_table() as outer:
    outer.write_bytes(b"parent")
    left_behind = Path(sys.argv[1])
    left_behind.mkdir()

    def use():
        with scratch_table() as own:
            assert own.parent != outer.parent
            assert not left_behind.exists()
            assert outer.read_bytes() == b"parent"

    print(forked(use))

# A child that leaves the block it was forked in does not remove the parent's file.
block = scratch_table()
table = block.__enter__()
table.write_bytes(b"parent")
print(forked(lambda: block.__exit__(None, None, None)))
print(table.exists())
block.__exit__(None, None, None)
print(table.parent.exists())
"""


_NOT_AS_ROOT = pytest.mark.skipif(
    sys.platform == "win32" or os.geteuid() == 0,
    reason="needs a directory whose permissions bind its owner",
)


@pytest.fixture
def scratch_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An empty temporary directory that this process and its children use."""
    root = tmp_path / "scratch"
    root.mkdir()
    monkeypatch.setenv("TMPDIR", str(root))
    monkeypatch.setattr(tempfile, "tempdir", None)
    return root


def _left(root: Path) -> list[Path]:
    return sorted(root.iterdir())


@contextmanager
def _child(mode: str) -> Generator[subprocess.Popen[str]]:
    """A child that runs *mode*, killed at the end of the block if it still runs."""
    with subprocess.Popen(
        [sys.executable, "-c", _CHILD, mode],
        env=child_environment({}),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    ) as child:
        try:
            yield child
        finally:
            if child.poll() is None:
                child.kill()


def _release(child: subprocess.Popen[str]) -> None:
    assert child.stdin is not None
    _ = child.stdin.write("\n")
    child.stdin.close()


def _run(program: str, *arguments: str) -> str:
    """Run *program* to its end in a new process and return what it printed."""
    completed = run_child(
        [sys.executable, "-c", program, *arguments], env=child_environment({})
    )
    assert completed.returncode == 0, completed.stderr
    return completed.stdout.strip()


def _sweep() -> None:
    """Use scratch for the first time in a new process, which removes what was left."""
    _ = _run(_CHILD, "use")


def _plant(root: Path, writer: str, token: str = "abcdefgh") -> Path:
    """A scratch directory that names *writer*, holding a file."""
    directory = root / f"{_PREFIX}{writer}-{token}"
    directory.mkdir(mode=0o700)
    _ = (directory / "table.parquet").write_bytes(b"left")
    return directory


def test_the_table_lies_in_a_private_directory_that_names_its_process(
    scratch_root: Path,
) -> None:
    with scratch_table() as table:
        directory = table.parent
        assert directory.parent == scratch_root
        assert not table.exists()
        assert directory.stat().st_mode & 0o777 == 0o700
        tag, _, _ = directory.name.removeprefix(_PREFIX).rpartition("-")
        assert tag == process_writer()
        assert parse_process_writer(tag) is not None
        _ = table.write_bytes(b"table")
    assert _left(scratch_root) == []


def test_two_blocks_of_one_process_have_directories_of_their_own(
    scratch_root: Path,
) -> None:
    with scratch_table() as first, scratch_table() as second:
        assert first.parent != second.parent
    assert _left(scratch_root) == []


def test_an_error_in_the_block_passes_and_removes_the_directory(
    scratch_root: Path,
) -> None:
    error = OSError(errno.EIO, "read failed")
    with pytest.raises(OSError) as raised, scratch_table() as table:
        _ = table.write_bytes(b"table")
        raise error
    assert raised.value is error
    assert _left(scratch_root) == []


@_NOT_AS_ROOT
def test_a_removal_that_fails_does_not_replace_the_error_of_the_block(
    scratch_root: Path,
) -> None:
    held: list[Path] = []
    try:
        with pytest.raises(ValueError, match="the block"), scratch_table() as table:
            held.append(table.parent)
            _ = table.write_bytes(b"table")
            table.parent.chmod(0o500)
            raise ValueError("the block")
    finally:
        for directory in held:
            if directory.exists():
                directory.chmod(0o700)


def test_processes_that_use_scratch_at_once_keep_each_others_directories(
    scratch_root: Path,
) -> None:
    with _child("hold_in_read") as first:
        first_table = Path(read_line(first).strip())
        with _child("hold_in_read") as second:
            second_table = Path(read_line(second).strip())
            _sweep()
            assert first_table.exists() and second_table.exists()
            for child in (first, second):
                _release(child)
                assert read_line(child).strip() == "3"
                assert child.wait(timeout=CHILD_TIMEOUT_SECONDS) == 0
    assert _left(scratch_root) == []


def test_the_next_process_removes_what_killed_processes_left(
    scratch_root: Path,
) -> None:
    with _child("hold_in_write") as writing, _child("hold_in_read") as reading:
        tables = [Path(read_line(child).strip()) for child in (writing, reading)]
        for child in (writing, reading):
            child.kill()
            _ = child.wait(timeout=CHILD_TIMEOUT_SECONDS)
    in_write, in_read = tables
    # A killed write leaves the hidden temporary file of the atomic write alone.
    [temporary] = in_write.parent.iterdir()
    assert temporary.name.startswith(".") and temporary.name.endswith(".tmp")
    assert in_read.exists()

    _sweep()

    assert _left(scratch_root) == []


def test_a_directory_of_another_locality_stays_though_its_pid_is_dead_here(
    scratch_root: Path,
) -> None:
    dead = process_writer(exited_pid())
    elsewhere = _plant(scratch_root, f"{dead.rsplit('.', 1)[0]}.000000000000")
    here = _plant(scratch_root, dead)

    _sweep()

    assert elsewhere.exists()
    assert not here.exists()


def _writer_of_boot(boot: str) -> str:
    """The tag of this process, which runs, as written in *boot*."""
    pid, _, locality = process_writer().split(".", 2)
    return f"{pid}.{boot}.{locality}"


def test_a_running_pid_keeps_its_directory_whatever_its_modification_time(
    scratch_root: Path,
) -> None:
    old = _plant(scratch_root, process_writer(), "oldoldol")
    os.utime(old, (0, 0))
    new = _plant(scratch_root, process_writer(), "newnewne")

    _sweep()

    assert _left(scratch_root) == sorted([old, new])


def test_a_boot_named_by_its_start_time_does_not_prove_a_reboot(
    scratch_root: Path,
) -> None:
    now = int(time.time())
    held = _plant(scratch_root, _writer_of_boot(f"boot_{now - 3600}"))

    _ = _run(_CHILD, "use_in_boot", f"boot:{now}")

    assert _left(scratch_root) == [held]


def test_another_boot_id_of_the_kernel_ends_the_process_whose_pid_runs_here(
    scratch_root: Path,
) -> None:
    _ = _plant(scratch_root, _writer_of_boot("linux_0b7e1d52-before"))

    _ = _run(_CHILD, "use_in_boot", "linux:9c41aa07-after")

    assert _left(scratch_root) == []


@pytest.mark.skipif(
    sys.platform != "linux",
    reason="only Linux derives the start time of a process from the wall clock",
)
@pytest.mark.parametrize("seconds", [10, 3600])
def test_a_step_of_the_wall_clock_does_not_take_the_table_of_a_running_read(
    scratch_root: Path, seconds: int
) -> None:
    with _child("hold_in_read") as reader:
        table = Path(read_line(reader).strip())

        _ = _run(_CHILD, "use_after_clock_step", str(seconds))

        assert table.exists()
        _release(reader)
        assert read_line(reader).strip() == "3"
        assert reader.wait(timeout=CHILD_TIMEOUT_SECONDS) == 0
    assert _left(scratch_root) == []


def test_a_process_sweeps_once_at_its_first_use(scratch_root: Path) -> None:
    left = scratch_root / f"{_PREFIX}{process_writer(exited_pid())}-abcdefgh"

    _ = _run(_CHILD, "use_twice_around_a_left_directory", str(left))

    assert _left(scratch_root) == [left]
    _sweep()
    assert _left(scratch_root) == []


def test_a_directory_of_another_user_stays(scratch_root: Path) -> None:
    other = _plant(scratch_root, process_writer(exited_pid()))

    _ = _run(_CHILD, "use_as_another_user")

    assert _left(scratch_root) == [other]


def test_a_link_and_a_file_that_match_stay_and_no_link_is_followed(
    scratch_root: Path, tmp_path: Path
) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    kept = outside / "kept"
    _ = kept.write_bytes(b"kept")
    dead = process_writer(exited_pid())
    link = scratch_root / f"{_PREFIX}{dead}-linklink"
    link.symlink_to(outside, target_is_directory=True)
    plain = scratch_root / f"{_PREFIX}{dead}-filefile"
    _ = plain.write_bytes(b"plain")
    unnamed = scratch_root / f"{_PREFIX}unnamed"
    unnamed.mkdir()
    left = _plant(scratch_root, dead)
    (left / "into").symlink_to(outside, target_is_directory=True)

    _sweep()

    assert _left(scratch_root) == sorted([link, plain, unnamed])
    assert kept.read_bytes() == b"kept"


@_NOT_AS_ROOT
def test_a_directory_that_cannot_be_read_does_not_fail_the_process(
    scratch_root: Path,
) -> None:
    unreadable = _plant(scratch_root, process_writer(exited_pid()))
    unreadable.chmod(0o000)
    try:
        _sweep()
    finally:
        if unreadable.exists():
            unreadable.chmod(0o700)


def test_processes_that_sweep_at_once_remove_every_directory(
    scratch_root: Path,
) -> None:
    dead = process_writer(exited_pid())
    for number in range(300):
        _ = _plant(scratch_root, dead, f"left{number:04d}")

    with _child("use_on_go") as first, _child("use_on_go") as second:
        for child in (first, second):
            assert read_line(child).strip() == "ready"
        for child in (first, second):
            _release(child)
        for child in (first, second):
            assert child.wait(timeout=CHILD_TIMEOUT_SECONDS) == 0

    assert _left(scratch_root) == []


def test_threads_that_make_the_first_use_together_keep_their_directories(
    scratch_root: Path,
) -> None:
    _ = _plant(scratch_root, process_writer(exited_pid()))

    assert _run(_CHILD, "use_from_threads") == "16"
    assert _left(scratch_root) == []


@pytest.mark.skipif(not hasattr(os, "fork"), reason="the platform cannot fork")
def test_a_forked_child_sweeps_anew_and_leaves_its_parents_directory(
    scratch_root: Path,
) -> None:
    left_behind = scratch_root / f"{_PREFIX}{process_writer(exited_pid())}-abcdefgh"

    assert _run(_FORKS, str(left_behind)).split() == ["0", "0", "True", "False"]


def _refused(directory: Path) -> ScratchUnavailable:
    with pytest.raises(ScratchUnavailable) as raised, scratch_table():
        pass
    message = str(raised.value)
    assert str(directory) in message
    assert "TMPDIR" in message
    return raised.value


def test_a_full_scratch_directory_is_named(
    scratch_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    full = OSError(errno.ENOSPC, "No space left on device")

    def refuse(prefix: str, dir: str) -> str:
        raise full

    monkeypatch.setattr(tempfile, "mkdtemp", refuse)

    assert _refused(scratch_root).__cause__ is full


def test_a_scratch_directory_removed_after_its_first_use_is_named(
    scratch_root: Path,
) -> None:
    with scratch_table():
        pass
    scratch_root.rmdir()

    assert isinstance(_refused(scratch_root).__cause__, FileNotFoundError)


def test_no_usable_temporary_directory_names_what_tmpdir_asks_for(
    scratch_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    missing = FileNotFoundError(errno.ENOENT, "No usable temporary directory found")

    def refuse() -> str:
        raise missing

    monkeypatch.delenv("TMPDIR")
    monkeypatch.setattr(tempfile, "gettempdir", refuse)

    with pytest.raises(ScratchUnavailable) as raised, scratch_table():
        pass

    assert "TMPDIR" in str(raised.value)
    assert raised.value.__cause__ is missing


def test_a_tmpdir_that_is_absent_at_the_first_use_is_refused(
    scratch_root: Path,
) -> None:
    scratch_root.rmdir()

    printed = _run(_CHILD, "print_root")

    assert printed.startswith("refused:")
    assert str(scratch_root) in printed


@_NOT_AS_ROOT
def test_a_tmpdir_that_takes_no_file_at_the_first_use_is_refused(
    scratch_root: Path,
) -> None:
    scratch_root.chmod(0o500)
    try:
        printed = _run(_CHILD, "print_root")
    finally:
        scratch_root.chmod(0o700)

    assert printed.startswith("refused:")
    assert str(scratch_root) in printed


@pytest.mark.parametrize("value", [None, ""])
def test_an_unset_or_empty_tmpdir_leaves_the_directory_to_python(
    scratch_root: Path, monkeypatch: pytest.MonkeyPatch, value: str | None
) -> None:
    if value is None:
        monkeypatch.delenv("TMPDIR")
    else:
        monkeypatch.setenv("TMPDIR", value)
    # The next variable that gettempdir reads, so the child stays in the test's own.
    monkeypatch.setenv("TEMP", str(scratch_root))

    root, chosen_by_python = _run(_CHILD, "print_root").splitlines()

    assert root == chosen_by_python == str(scratch_root)


def test_the_error_of_a_write_in_the_block_is_named_by_its_caller(
    scratch_root: Path,
) -> None:
    full = OSError(errno.ENOSPC, "No space left on device")

    error = scratch_unavailable(full)

    assert str(scratch_root) in str(error)
    assert "TMPDIR" in str(error)
    assert "No space left on device" in str(error)
    assert not isinstance(error, OSError)


def test_importing_the_module_loads_no_pandas() -> None:
    code = (
        "import sys, mosaic.core.pipeline.track_scratch; print('pandas' in sys.modules)"
    )
    assert run_fresh(code) == "False"

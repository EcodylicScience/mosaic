"""Scratch files of converted tables, and the removal of those that a kill left.

A conversion that keeps no table in the dataset writes it to a file of the
temporary directory, reads it and removes it. That directory is ``TMPDIR`` when it
is set and not empty, used as given and with no fallback, and else
:func:`tempfile.gettempdir`. Each file has a directory of its own,
``mosaic-tracks-<writer>-<random>``, which its owner alone can read and which
also takes the hidden temporary file of an atomic write. ``<writer>`` is the tag of
:func:`~mosaic.core.pipeline.atomic_temps.process_writer`.

A process that is killed runs no handler and leaves its directory. The first use of
:func:`scratch_table` in a process removes the directories of the processes that are
known to be gone
(:func:`~mosaic.core.pipeline.atomic_temps.process_is_dead_without_clocks`). One of
another host or pid namespace, of a running pid or of another user stays.

Importing this module imports the standard library and
:mod:`~mosaic.core.pipeline.atomic_temps`.
"""

from __future__ import annotations

import functools
import os
import shutil
import stat
import sys
import tempfile
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Final

from .atomic_temps import (
    parse_process_writer,
    process_is_dead_without_clocks,
    process_writer,
)

__all__ = ["ScratchUnavailable", "scratch_table", "scratch_unavailable"]

_PREFIX: Final = "mosaic-tracks-"
_TABLE_NAME: Final = "table.parquet"


class ScratchUnavailable(RuntimeError):
    """The temporary directory takes no scratch file: it is full, absent or closed.

    It is no :class:`OSError`, which a reader of tables can take for a table that
    is not there.
    """


def _scratch_root() -> str:
    """The directory that holds the scratch directories.

    ``tempfile.gettempdir`` passes over a ``TMPDIR`` that takes no file, so a set
    one is read here and not through it.

    Raises:
        FileNotFoundError: When ``TMPDIR`` is unset or empty and Python finds no
            usable temporary directory.
    """
    return os.environ.get("TMPDIR") or tempfile.gettempdir()


def scratch_unavailable(error: OSError) -> ScratchUnavailable:
    """The error for a scratch file that *error* kept from being written.

    Raise it from *error*, so that it stays the cause.

    Args:
        error: What the creation or the write of the file raised.
    """
    try:
        directory = _scratch_root()
    except OSError:
        directory = "any temporary directory of the system"
    return ScratchUnavailable(
        f"cannot write a scratch file in {directory}: {error}. Set TMPDIR to a "
        "directory that exists, is writable and has free space, or free space there."
    )


def _is_left_behind(directory: Path) -> bool:
    """Whether *directory* is a scratch directory of this user whose process is gone."""
    tag = directory.name.removeprefix(_PREFIX).rpartition("-")[0]
    writer = parse_process_writer(tag)
    if writer is None:
        return False
    try:
        status = directory.lstat()
    except OSError:
        return False
    if not stat.S_ISDIR(status.st_mode):
        return False
    if sys.platform != "win32" and status.st_uid != os.getuid():
        return False
    return process_is_dead_without_clocks(writer)


@functools.cache
def _remove_left_directories(pid: int) -> None:
    """Remove the scratch directories that dead processes left, once for each *pid*.

    The cache is keyed by the calling process, so a forked child, which inherits the
    cache of its parent, sweeps for itself. Two threads or processes that sweep at
    once remove the same directories, and each passes over what is already gone.
    """
    try:
        root = Path(_scratch_root())
        directories = list(root.glob(f"{_PREFIX}*"))
    except OSError:
        return
    for directory in directories:
        if _is_left_behind(directory):
            # On Windows an open file cannot be removed: a later process tries again.
            shutil.rmtree(directory, ignore_errors=True)


@contextmanager
def scratch_table() -> Generator[Path]:
    """Yield the path of a parquet file in a new scratch directory, removed on exit.

    The directory lies in ``TMPDIR``, which is used as given when it is set and not
    empty, with no fallback to another directory, and else in
    :func:`tempfile.gettempdir`. The file does not exist yet. The directory goes with
    all it holds, also when the block raises. A removal that fails raises nothing and
    leaves the directory for a later process.

    Yields:
        The path the block writes its table to.

    Raises:
        ScratchUnavailable: The directory cannot be created. The context raises it
            for its own work alone: an :class:`OSError` of the block, such as a
            write to a full disk, passes unchanged, and the block turns that of its
            write into this error with :func:`scratch_unavailable`.
    """
    owner = os.getpid()
    _remove_left_directories(owner)
    try:
        directory = Path(
            tempfile.mkdtemp(
                prefix=f"{_PREFIX}{process_writer(owner)}-", dir=_scratch_root()
            )
        )
    except OSError as error:
        raise scratch_unavailable(error) from error
    try:
        yield directory / _TABLE_NAME
    finally:
        # A child forked inside the block leaves it too, and the file is not its own.
        if os.getpid() == owner:
            shutil.rmtree(directory, ignore_errors=True)

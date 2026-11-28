"""Detect a change to an index file between two reads by comparing its stamps."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

__all__ = ["FileStamp", "IndexStamp", "file_stamp"]

type FileStamp = tuple[int, int, int] | None
"""A file's ``st_mtime_ns``, ``st_size`` and ``st_ino``, ``None`` when absent."""


def file_stamp(path: Path | None) -> FileStamp:
    """Stat *path* now: its modification time, size and inode.

    ``None`` for no path and for a file that is absent, so a file appearing,
    changing or being replaced is a change of the stamp.
    """
    if path is None:
        return None
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return (stat.st_mtime_ns, stat.st_size, stat.st_ino)


@dataclass(frozen=True, slots=True)
class IndexStamp:
    """The modification time and size of an index file when it was read.

    A stamp costs a stat, where a digest costs a read of the file. A rewrite that
    keeps the file's size is missed when the file system records the same
    modification time for it. A file that was absent stamps as absent, and its
    appearing is then a change.
    """

    path: Path
    exists: bool
    mtime_ns: int = 0
    size: int = 0

    @classmethod
    def of(cls, path: Path) -> IndexStamp:
        """Stat *path* now. Return an absent stamp for a missing file."""
        try:
            status = path.stat()
        except OSError:
            return cls(path=path, exists=False)
        return cls(
            path=path, exists=True, mtime_ns=status.st_mtime_ns, size=status.st_size
        )

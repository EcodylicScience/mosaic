"""Detect a change to an index file between two reads by comparing its stamps."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .verified_view import ReadMode, read_mode

__all__ = ["FileStamp", "IndexStamp", "file_stamp"]

type FileStamp = tuple[int, int, int] | None
"""A file's ``st_mtime_ns``, ``st_size`` and ``st_ino``, ``None`` when absent."""


def file_stamp(path: Path | None) -> FileStamp:
    """The stamp of *path*: its modification time, size and inode.

    ``None`` for no path and for a file that is absent. A file appearing,
    changing or being replaced changes the stamp.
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

    A process in attempt mode reads an index merged with the changes it has
    recorded and not yet committed, which leave the file as it is. ``pending`` counts
    those changes, so a view built before one reads as moved after it.

    ``read`` is how the context that stamped the file reads it
    (:func:`~mosaic.core.pipeline.verified_view.read_mode`), so a view built from
    reads for display, or inside a pin, reads as moved to a verified read.
    """

    path: Path
    exists: bool
    mtime_ns: int = 0
    size: int = 0
    pending: int = 0
    read: ReadMode = (False, None)

    @classmethod
    def of(cls, path: Path, *, pending: int = 0) -> IndexStamp:
        """Stat *path* now, in the read mode of the context. Absent for a missing file.

        Args:
            path: The index file.
            pending: How many uncommitted changes the reading process holds for it.
        """
        read = read_mode(path)
        try:
            status = path.stat()
        except OSError:
            return cls(path=path, exists=False, pending=pending, read=read)
        return cls(
            path=path,
            exists=True,
            mtime_ns=status.st_mtime_ns,
            size=status.st_size,
            pending=pending,
            read=read,
        )

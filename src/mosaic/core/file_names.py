"""What a file system takes for one file: folded names and file identities.

Importing this module imports the standard library only.
"""

from __future__ import annotations

import unicodedata
from pathlib import Path

__all__ = ["file_identity", "folded_name"]


def file_identity(path: Path) -> tuple[int, int] | None:
    """The device and inode of the file at *path*, ``None`` when there is none."""
    try:
        status = path.stat()
    except FileNotFoundError:
        return None
    return status.st_dev, status.st_ino


def folded_name(name: str) -> str:
    """*name* as a file system that ignores letter case and normalization reads it."""
    return unicodedata.normalize("NFD", name).casefold()

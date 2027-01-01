"""What a file system takes for one file: folded names and file identities.

Importing this module imports the standard library only.
"""

from __future__ import annotations

import os
import unicodedata
from pathlib import Path

__all__ = ["file_identity", "folded_name", "one_entry", "one_file"]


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


def one_file(first: Path, second: Path) -> bool:
    """Whether both paths name one file or folder that is there."""
    try:
        return os.path.samefile(first, second)
    except (OSError, ValueError):
        return False


def one_entry(first: Path, second: Path) -> bool:
    """Whether both paths lead to one entry of one folder.

    A disk that ignores case or Unicode form reaches one entry under each of its
    spellings. Two hard links are one file at two entries, which the folder
    lists both.
    """
    if not one_file(first, second):
        return False
    if first.is_dir():
        return True
    if not one_file(first.parent, second.parent):
        return False
    if first.name == second.name:
        return True
    listed = os.listdir(first.parent)
    return first.name not in listed or second.name not in listed

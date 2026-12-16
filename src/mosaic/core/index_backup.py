"""One backup of an index file before a writer rewrites it.

A leaf module, so the media and pipeline writers share it without either importing
the other.
"""

from __future__ import annotations

import shutil
from datetime import datetime, timezone
from pathlib import Path

__all__ = ["backup_index", "backup_index_text"]


def backup_index(index_path: Path) -> Path:
    """Copy *index_path* aside under a UTC timestamp before it is rewritten.

    The copy is the only record of the index in its earlier shape: a re-probe
    changes the schema, a re-address rewrites run-id and path cells, and a prune
    drops rows that are not otherwise recoverable. The name appends
    ``.<UTC second>.backup`` to the whole file name (``with_name``, because
    replacing ``.csv`` would put a second backup spelling in one root). The
    ``.backup`` suffix is not an index or media extension, so a backup is never
    picked up by a later scan.

    The name is unique: a backup that a second call makes in the same second takes
    a numbered suffix and leaves the first as it is, so the earliest copy of an
    index that several writes touch is kept.
    """
    backup = _reserve_backup(index_path)
    _ = shutil.copy2(index_path, backup)
    return backup


def backup_index_text(index_path: Path, text: str) -> Path:
    """Write *text* aside as the backup of *index_path*, named as :func:`backup_index` names it.

    For a caller that holds the rows an index started from and writes the index
    after it has them, so the backup is of those rows and not of whatever the file
    holds when the backup is made.
    """
    backup = _reserve_backup(index_path)
    _ = backup.write_text(text, encoding="utf-8")
    return backup


def _reserve_backup(index_path: Path) -> Path:
    """Create the empty file of the next unused backup name of *index_path*."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    attempt = 0
    while True:
        suffix = stamp if attempt == 0 else f"{stamp}-{attempt}"
        backup = index_path.with_name(f"{index_path.name}.{suffix}.backup")
        try:
            backup.touch(exist_ok=False)
        except FileExistsError:
            attempt += 1
            continue
        return backup

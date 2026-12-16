"""One backup of an index file before a writer rewrites it.

A leaf module, so the media and pipeline writers share it without either importing
the other.
"""

from __future__ import annotations

import shutil
from datetime import datetime, timezone
from pathlib import Path

__all__ = ["backup_index"]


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
        break
    _ = shutil.copy2(index_path, backup)
    return backup

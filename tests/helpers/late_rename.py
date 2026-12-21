"""A writer that renames its staged file into place after another writer's rename.

A holder that stalls between its build and its rename can rename its output over a
newer one at the same path. :func:`rename_over_late` makes each file whose name ends
with one of the given endings another writer's the moment it is renamed into place, and reports the
digest of the bytes the renaming writer staged. A row that records the digest of the
destination after the rename records the other writer's bytes.
"""

from __future__ import annotations

import os
from collections.abc import Collection
from pathlib import Path

import pandas as pd
import pytest

from mosaic.core.pipeline.file_digest import file_digest

__all__ = ["rename_over_late"]


def _another_writers(target: Path) -> None:
    """Give *target* the bytes of another writer, still readable as its own kind."""
    if target.suffix == ".parquet":
        other = pd.read_parquet(target)
        for column in other.select_dtypes(include="number").columns:
            if column not in {"frame", "id"}:
                other[column] = other[column] + 1000.0
        other.to_parquet(target, index=False)
        return
    target.write_bytes(target.read_bytes() + b"\0another writer")


def rename_over_late(
    monkeypatch: pytest.MonkeyPatch, endings: Collection[str]
) -> dict[Path, str]:
    """Rename each staged file whose name ends with one of *endings*, then replace it with another's.

    The result maps each destination to the digest of the bytes the renaming writer
    staged.
    """
    staged: dict[Path, str] = {}
    real_replace = os.replace

    def replace(source: str | Path, destination: str | Path) -> None:
        target = Path(destination)
        if not target.name.endswith(tuple(endings)):
            real_replace(source, destination)
            return
        staged[target] = file_digest(Path(source))
        real_replace(source, destination)
        _another_writers(target)

    monkeypatch.setattr(os, "replace", replace)
    return staged

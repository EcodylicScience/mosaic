"""Replace a table on disk at the moment a chained op first reads it."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from mosaic.core.pipeline.writers import write_parquet_atomic

__all__ = ["replace_before_first_read"]


def replace_before_first_read(
    monkeypatch: pytest.MonkeyPatch, target: Path, replacement: pd.DataFrame
) -> list[Path]:
    """Write *replacement* over *target* as the first read of *target* begins.

    The write renames a new file over the path, as an upstream publish does. The
    read that triggered it goes on: a reader that opened the path before still
    holds the old file, and one that opens it now gets the new one.

    Returns:
        A list that holds *target* once the replacement has happened.
    """
    real = pd.read_parquet
    swapped: list[Path] = []

    def read_parquet(source: object, *args: object, **kwargs: object) -> pd.DataFrame:
        name = (
            source if isinstance(source, str | Path) else getattr(source, "name", None)
        )
        if not swapped and isinstance(name, str | Path) and Path(name) == target:
            _ = write_parquet_atomic(replacement, target)
            swapped.append(target)
        return real(source, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(pd, "read_parquet", read_parquet)
    return swapped

"""The digest of a source table is read once while the file stays as it is."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from mosaic.core.pipeline.writers import write_parquet_atomic
from mosaic.tracking.ops.chained_tracks import table_composition, table_digest


def _write(path: Path, values: list[int]) -> None:
    write_parquet_atomic(pd.DataFrame({"frame": values}), path)


def test_an_unchanged_table_is_digested_once(
    tmp_path: Path, digest_reads: list[Path]
) -> None:
    source = tmp_path / "a.parquet"
    _write(source, [0, 1, 2])
    first = table_composition("row", table_digest(source))
    second = table_composition("row", table_digest(source))
    assert first == second
    assert digest_reads == [source]


def test_a_table_written_again_is_digested_again(
    tmp_path: Path, digest_reads: list[Path]
) -> None:
    source = tmp_path / "a.parquet"
    _write(source, [0, 1, 2])
    before = table_composition("row", table_digest(source))
    _write(source, [0, 1, 2, 3])
    after = table_composition("row", table_digest(source))
    assert before != after
    assert digest_reads == [source, source]

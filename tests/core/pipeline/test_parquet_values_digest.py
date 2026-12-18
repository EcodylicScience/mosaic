"""The digest of a parquet table's values, which no parquet writer moves.

pyarrow ships no type stubs, so the writer calls here leave their results unknown to
the type checker. The file-level directives below cover the unknown types of
pyarrow alone, and this module holds every test that writes a table through it.
"""

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from mosaic.core.pipeline import parquet_reader
from mosaic.core.pipeline.parquet_reader import ParquetUnreadable, values_digest


def _mixed_frame() -> pd.DataFrame:
    """One table of every column kind a tracks table holds, with nulls in each."""
    return pd.DataFrame(
        {
            "frame": pd.array([0, 1, 2, 3, 4, 5], dtype="Int64"),
            "id": pd.array([1, None, 1, 2, 2, None], dtype="Int64"),
            "x": [0.5, np.nan, -0.0, 2.25, 1e300, 3.0],
            "flag": pd.array([True, False, None, True, True, False], dtype="boolean"),
            "group": ["g", "g", None, "h", "", "g"],
            "stamp": [
                pd.Timestamp("2026-01-01"),
                pd.NaT,
                pd.Timestamp("2026-01-03"),
                pd.Timestamp("2026-01-04"),
                pd.Timestamp("2026-01-05"),
                pd.NaT,
            ],
        }
    )


_CONTENT_CHANGES: dict[str, Callable[[pd.DataFrame], pd.DataFrame]] = {
    "a value": lambda frame: frame.assign(x=frame["x"] + 1.0),
    "a type": lambda frame: frame.assign(frame=frame["frame"].astype("Int32")),
    "a name": lambda frame: frame.rename(columns={"x": "y"}),
    "the column order": lambda frame: frame[
        ["x", *[column for column in frame.columns if column != "x"]]
    ],
    "the row order": lambda frame: frame.iloc[::-1].reset_index(drop=True),
    "a row": lambda frame: frame.iloc[:-1],
    "a null replaced by an empty string": lambda frame: frame.assign(
        group=["g", "g", "", "h", "", "g"]
    ),
    "a null replaced by zero": lambda frame: frame.assign(
        id=pd.array([1, 0, 1, 2, 2, None], dtype="Int64")
    ),
}


class TestValuesDigest:
    """A digest of a table's column names, Arrow types and values."""

    def test_the_writer_and_its_options_do_not_move_it(self, tmp_path: Path) -> None:
        frame = _mixed_frame()
        table = pa.Table.from_pandas(frame, preserve_index=False)
        plain = table.replace_schema_metadata(None)
        written: dict[str, dict[str, Any]] = {
            "default": {},
            "zstd": {"compression": "zstd"},
            "none": {"compression": "none", "use_dictionary": False},
            "small-groups": {"row_group_size": 2},
            "old-format": {"version": "2.4", "data_page_version": "1.0"},
        }
        digests: set[str] = set()
        for name, options in written.items():
            path = tmp_path / f"{name}.parquet"
            pq.write_table(table, path, **options)
            digests.add(values_digest(path))
        stripped = tmp_path / "no-metadata.parquet"
        pq.write_table(plain, stripped)
        digests.add(values_digest(stripped))
        assert len(digests) == 1

    def test_the_batch_size_does_not_move_it(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = tmp_path / "t.parquet"
        _mixed_frame().to_parquet(path, index=False)
        whole = values_digest(path)
        monkeypatch.setattr(parquet_reader, "VALUES_DIGEST_BATCH_ROWS", 2)
        assert values_digest(path) == whole

    @pytest.mark.parametrize(
        "change", list(_CONTENT_CHANGES.values()), ids=list(_CONTENT_CHANGES)
    )
    def test_a_change_of_content_moves_it(
        self,
        tmp_path: Path,
        change: Callable[[pd.DataFrame], pd.DataFrame],
    ) -> None:
        before = tmp_path / "before.parquet"
        after = tmp_path / "after.parquet"
        frame = _mixed_frame()
        frame.to_parquet(before, index=False)
        change(frame).to_parquet(after, index=False)
        assert values_digest(before) != values_digest(after)

    def test_a_dictionary_column_digests_as_its_values(self, tmp_path: Path) -> None:
        plain = pa.table({"a": ["x", "y", "x", None]})
        encoded = pa.table({"a": plain["a"].dictionary_encode()})
        first, second = tmp_path / "plain.parquet", tmp_path / "encoded.parquet"
        pq.write_table(plain, first)
        pq.write_table(encoded, second)
        assert values_digest(first) == values_digest(second)

    def test_a_table_without_rows_has_a_digest(self, tmp_path: Path) -> None:
        path = tmp_path / "empty.parquet"
        _mixed_frame().iloc[:0].to_parquet(path, index=False)
        assert values_digest(path)

    def test_an_unreadable_file_raises(self, tmp_path: Path) -> None:
        path = tmp_path / "torn.parquet"
        path.write_bytes(b"PAR1 not a table")
        with pytest.raises(ParquetUnreadable):
            _ = values_digest(path)
